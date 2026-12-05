"""2안 상위 판정 — 소형 VLM으로 옷차림 비교.

answer_mode
- attributes (기본): 주인/반출자 각각의 콜라주에 옷차림 속성 yes/no 질문 10개
                     (로고·줄무늬·후드·지퍼 재킷·니트·반팔·가방·어두운 상의·갈색/빨강 계열 상의·겉옷)
                     → 첫 토큰 확률로 P(yes) 벡터 → 코드에서 비교.
                     방향과 무관한 속성 차이 ≥ d_theft → THEFT / 모든 차이 ≤ d_owner → OWNER / 그 외 UNKNOWN.
                     보는 방향에 따라 보였다 안 보였다 하는 속성(view_dependent: 로고·줄무늬)만 다르면 UNKNOWN
                     (같은 사람이 정면 ↔ 뒷모습으로 돌아온 N1에서 오경보가 나지 않게)
                     조합 판정(views ≥ 2): 서로 다른 crop 묶음으로 콜라주를 여러 개 만들어 속성을 따로 묻고,
                     어느 묶음 조합에서도 다른 속성만 차이로 인정 / 같음은 묶음 평균으로 판단.
                     소형 VLM은 "두 이미지 비교"보다 "한 이미지의 속성 인식"을 훨씬 안정적으로 한다 (실측).
                     어떤 속성이 달랐는지가 그대로 판정 근거가 된다.
- logprob          : 두 콜라주를 함께 주고 "같은 옷인가?" yes/no 확률 → P(같은 옷)
- json             : 같은 질문을 JSON(same_outfit, confidence, differences)으로 — Ollama 등 logprob 미지원 서버용

머리 영역은 회색으로 가린다 (얼굴 사용 금지) + 프롬프트에서도 옷차림만 보라고 명시한다.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from theft_core.config import Config
from theft_core.judge.base import HeavyJudge
from theft_core.tracks import mask_head
from theft_core.types import HeavyResult, PersonCrop, Verdict

from .vlm_client import VLMClient

# ---------------------------------------------------------------------- prompts
PAIR_SYSTEM = (
    "You are a careful visual inspector comparing the CLOTHING of people in fixed-camera surveillance crops. "
    "Heads are intentionally grayed out; never use faces or identity. Compare only: clothing colors, "
    "patterns / logos / printed text / stripes, garment type (hoodie, zip jacket, coat, shirt, sweater), "
    "sleeve length, trousers/skirt, and carried items (bag, backpack, hat). "
    "The same person may appear from the front, side or back, under different lighting, or partially cut off "
    "by the image border; those differences alone do NOT mean a different outfit.")

PAIR_JSON_PROMPT = (
    "Image 1 shows several views of PERSON A. Image 2 shows several views of PERSON B.\n"
    "Is PERSON B wearing the same outfit as PERSON A?\n"
    "Reply with JSON only, no other text:\n"
    '{"same_outfit": "yes" | "no" | "unsure", "confidence": <0.0-1.0>, '
    '"differences": "<one short phrase, or none>"}')

PAIR_YESNO_PROMPT = (
    "Image 1 shows several views of PERSON A. Image 2 shows several views of PERSON B.\n"
    "Is PERSON B wearing the same outfit as PERSON A (same clothes, same patterns/logos, same garment types, "
    "same carried items)?\nAnswer with exactly one word: yes or no.")

ATTR_SYSTEM = (
    "You inspect the CLOTHING of one person shown in several surveillance crops of the same person. "
    "The head is grayed out on purpose. Answer only about clothing and carried items.")

DEFAULT_ATTRIBUTES: Dict[str, str] = {
    "logo": "Does the person's top have a printed logo, graphic or text on it?",
    "stripes": "Does the clothing have stripes (for example striped cuffs, hem or sleeves)?",
    "hood": "Is the person wearing a hoodie?",
    "zip_jacket": "Is the top a zip-up jacket (not a knit sweater)?",
    "knit": "Is the top a knitted sweater?",
    "short_sleeve": "Is the person wearing short sleeves?",
    "bag": "Is the person carrying a bag or backpack?",
    # 색 (T1: 색만 다른 도난). 무늬·형태 질문만으로는 색 차이를 볼 수 없다
    "dark_top": "Is the person's top black or very dark colored?",
    "warm_top": "Is the person's top brown, beige, orange, red or maroon?",
    # 옷 종류 (T3: 같은 색, 다른 종류). 겉옷 여부는 보는 방향과 무관 (실측 c016: 검정 패딩 vs 검정 긴팔 티)
    "outerwear": "Is the person wearing a jacket, padded coat or other outerwear over their clothes?",
}


# ---------------------------------------------------------------------- helpers
def collage(crops: List[PersonCrop], tile_h: int, head_ratio: float, gap: int = 6) -> np.ndarray:
    tiles = []
    for c in crops:
        img = mask_head(c, head_ratio)
        w = max(16, int(round(img.shape[1] * tile_h / img.shape[0])))
        tiles.append(cv2.resize(img, (w, tile_h), interpolation=cv2.INTER_AREA))
        tiles.append(np.full((tile_h, gap, 3), 255, np.uint8))
    return np.hstack(tiles[:-1]) if tiles else np.full((tile_h, tile_h // 2, 3), 127, np.uint8)


def parse_answer(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------- judge
class VLMJudge(HeavyJudge):
    name = "vlm"

    def __init__(self, params: Dict[str, Any], head_ratio: float):
        super().__init__(params, head_ratio)
        p = params
        self.client = VLMClient(api=p.get("api", "openai"), url=p.get("url", "http://127.0.0.1:8090"),
                                model=str(p.get("model", "vlm")), timeout=float(p.get("timeout", 90)),
                                temperature=float(p.get("temperature", 0.0)), max_tokens=int(p.get("max_tokens", 160)),
                                keep_alive=str(p.get("keep_alive", "30m")), json_mode=bool(p.get("json_mode", True)),
                                extra_body=p.get("extra_body"))
        self.tile_h = int(p.get("tile_h", 224))
        default_mode = "attributes" if self.client.api == "openai" else "json"
        self.answer_mode = str(p.get("answer_mode", default_mode))
        if self.answer_mode in ("attributes", "logprob") and self.client.api != "openai":
            raise ValueError(f"answer_mode={self.answer_mode} needs token logprobs (api: openai)")
        # attributes
        self.attributes: Dict[str, str] = dict(p.get("attributes") or DEFAULT_ATTRIBUTES)
        self.d_theft = float(p.get("d_theft", 0.7))   # 방향과 무관한 속성의 P(yes) 차이 ≥ → THEFT
        self.d_owner = float(p.get("d_owner", 0.4))   # 모든 속성 차이 ≤ → OWNER
        # 보는 방향에 따라 보였다 안 보였다 하는 속성(앞판 로고·줄무늬): 같은 사람이 다른 방향에서 돌아오면(N1) 달라 보인다.
        # 이 속성'만' 다르면 도난 근거로 쓰지 않고 보류 (실측: c027 같은 점퍼, 줄무늬 차이 0.996)
        self.view_dependent = set(p.get("view_dependent", ["logo", "stripes"]))
        # logprob
        self.p_owner = float(p.get("p_owner", 0.7))
        self.p_theft = float(p.get("p_theft", 0.3))
        # json
        self.conf_min = float(p.get("conf_min", 0.6))
        self.debug_dir = p.get("debug_dir")           # 지정 시 VLM에 보낸 이미지를 저장 (판정 근거 확인용)
        self._n_calls = 0

    # ------------------------------------------------------------------ api
    def compare(self, owner: List[PersonCrop], taker: List[PersonCrop]) -> HeavyResult:
        t0 = time.perf_counter()
        img_a = collage(owner, self.tile_h, self.head_ratio)
        img_b = collage(taker, self.tile_h, self.head_ratio)
        detail: Dict[str, Any] = {"n_owner": len(owner), "n_taker": len(taker), "mode": self.answer_mode}
        dumped = self._dump(img_a, img_b)
        if dumped:
            detail["image"] = dumped
        try:
            if self.answer_mode == "attributes":
                verdict, score = self._by_attributes(img_a, img_b, detail)
            elif self.answer_mode == "logprob":
                verdict, score = self._by_pair_logprob(img_a, img_b, detail)
            else:
                verdict, score = self._by_pair_json(img_a, img_b, detail)
        except Exception as e:  # 서버 오류/시간 초과 → 판정 보류 (오답보다 높은 부분 점수)
            detail["error"] = str(e)[:200]
            verdict, score = Verdict.UNKNOWN, 0.5
        return HeavyResult(verdict, score, (time.perf_counter() - t0) * 1e3, detail)

    def observe(self, crops: List[PersonCrop]) -> int:
        """B2: 화면의 사람마다 속성 질문 전체를 수행하는 비용."""
        for c in crops:
            img = collage([c], self.tile_h, self.head_ratio)
            try:
                if self.answer_mode == "attributes":
                    self._attribute_vector(img)
                else:
                    self.client.chat(ATTR_SYSTEM, "Describe this person's clothing in one short sentence.", [img],
                                     json_mode=False, max_tokens=40)
            except Exception:
                pass
        return len(crops)

    def warmup(self) -> None:
        """모델을 GPU 메모리에 올리고 첫 실행 지연을 측정에서 제외."""
        dummy = np.full((self.tile_h, self.tile_h // 2, 3), 127, np.uint8)
        self.client.chat(ATTR_SYSTEM, "Is this image gray? Answer yes or no.", [dummy], json_mode=False, max_tokens=1)

    # ------------------------------------------------------------------ modes
    def _attribute_vector(self, img: np.ndarray) -> Dict[str, Optional[float]]:
        return {k: self.client.p_yes(ATTR_SYSTEM, q, img) for k, q in self.attributes.items()}

    def compare_views(self, views) -> HeavyResult:
        """조합 판정 (attributes 모드): crop 묶음마다 속성 벡터를 따로 구한 뒤
        - 차이 근거(THEFT): 주인 묶음 × 반출자 묶음 모든 조합에서 차이가 d_theft 이상인 속성만 인정 (최소 차이)
        - 같음 근거(OWNER): 묶음 평균끼리의 차이로 판단 (우연한 한 묶음의 잡음이 평균으로 줄어듦)
        묶음이 1개면 compare()와 같다."""
        if self.answer_mode != "attributes" or len(views) <= 1:
            return super().compare_views(views)
        t0 = time.perf_counter()
        detail: Dict[str, Any] = {"n_owner": sum(len(o) for o, _ in views), "n_taker": sum(len(t) for _, t in views),
                                  "mode": self.answer_mode, "n_views": len(views)}
        try:
            vas = [self._attribute_vector(collage(o, self.tile_h, self.head_ratio)) for o, _ in views]
            vbs = [self._attribute_vector(collage(t, self.tile_h, self.head_ratio)) for _, t in views]
            verdict, score = self._decide(vas, vbs, detail)
        except Exception as e:
            detail["error"] = str(e)[:200]
            verdict, score = Verdict.UNKNOWN, 0.5
        return HeavyResult(verdict, score, (time.perf_counter() - t0) * 1e3, detail)

    def _by_attributes(self, img_a, img_b, detail):
        return self._decide([self._attribute_vector(img_a)], [self._attribute_vector(img_b)], detail)

    def _decide(self, vas: List[Dict[str, Optional[float]]], vbs: List[Dict[str, Optional[float]]], detail):
        def mean(vs, k):
            xs = [v[k] for v in vs if v[k] is not None]
            return sum(xs) / len(xs) if xs else None

        ma = {k: mean(vas, k) for k in self.attributes}
        mb = {k: mean(vbs, k) for k in self.attributes}
        detail["owner_attrs"] = {k: None if v is None else round(v, 3) for k, v in ma.items()}
        detail["taker_attrs"] = {k: None if v is None else round(v, 3) for k, v in mb.items()}
        if len(vas) > 1 or len(vbs) > 1:
            detail["owner_views"] = [{k: None if x is None else round(x, 3) for k, x in v.items()} for v in vas]
            detail["taker_views"] = [{k: None if x is None else round(x, 3) for k, x in v.items()} for v in vbs]
        mdiff = {k: abs(ma[k] - mb[k]) for k in self.attributes if ma[k] is not None and mb[k] is not None}
        if not mdiff:
            detail["error"] = "no yes/no answers"
            return Verdict.UNKNOWN, 0.5
        # 모든 묶음 조합에서의 최소 차이 = 어느 묶음을 골라도 다르다고 나오는 정도
        diffs = {}
        for k in mdiff:
            ds = [abs(a[k] - b[k]) for a in vas for b in vbs if a[k] is not None and b[k] is not None]
            diffs[k] = min(ds) if ds else 0.0
        dmax = max(diffs.values())
        strong = {k: v for k, v in diffs.items() if k not in self.view_dependent}
        smax = max(strong.values()) if strong else 0.0
        found = sorted((k for k, v in diffs.items() if v >= self.d_theft), key=lambda k: -diffs[k])
        mmax = max(mdiff.values())
        detail["max_diff"] = round(dmax, 3)
        if len(vas) > 1 or len(vbs) > 1:
            detail["mean_max_diff"] = round(mmax, 3)
        detail["differences"] = ",".join(found) if found else "none"
        score = 1.0 - mmax                                   # P(같은 옷) 대용
        if smax >= self.d_theft:                             # 방향과 무관한 속성(색·소매·가방·후드…)이 다름
            return Verdict.THEFT, score
        if dmax >= self.d_theft:                             # 로고·줄무늬만 다름 → 방향 차이일 수 있음
            detail["view_dependent_only"] = True
            return Verdict.UNKNOWN, score
        if mmax <= self.d_owner:                             # 묶음 평균끼리 모든 속성이 거의 같음
            return Verdict.OWNER, score
        return Verdict.UNKNOWN, score

    def _by_pair_logprob(self, img_a, img_b, detail):
        r = self.client.chat(PAIR_SYSTEM, PAIR_YESNO_PROMPT, [img_a, img_b], json_mode=False,
                             max_tokens=1, top_logprobs=10)
        probs = r.first_token_probs or {}
        py = sum(v for k, v in probs.items() if k.strip().lower().startswith("yes"))
        pn = sum(v for k, v in probs.items() if k.strip().lower().startswith("no"))
        detail.update({"raw": r.text[:20], "p_yes": round(py, 4), "p_no": round(pn, 4)})
        if py + pn < 0.2:
            detail["error"] = "no yes/no token"
            return Verdict.UNKNOWN, 0.5
        p_same = py / (py + pn)
        if p_same >= self.p_owner:
            return Verdict.OWNER, p_same
        if p_same <= self.p_theft:
            return Verdict.THEFT, p_same
        return Verdict.UNKNOWN, p_same

    def _by_pair_json(self, img_a, img_b, detail):
        r = self.client.chat(PAIR_SYSTEM, PAIR_JSON_PROMPT, [img_a, img_b])
        ans = parse_answer(r.text)
        detail["raw"] = r.text[:300]
        if not ans:
            detail["error"] = "unparsable"
            return Verdict.UNKNOWN, 0.5
        same = str(ans.get("same_outfit", "unsure")).strip().lower()
        try:
            conf = min(max(float(ans.get("confidence", 0.5)), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.5
        detail["differences"] = str(ans.get("differences", ""))[:120]
        if same == "yes":  # P(같은 옷) = 0.5에서 확신도만큼 이동
            return (Verdict.OWNER if conf >= self.conf_min else Verdict.UNKNOWN), 0.5 + 0.5 * conf
        if same == "no":
            return (Verdict.THEFT if conf >= self.conf_min else Verdict.UNKNOWN), 0.5 - 0.5 * conf
        return Verdict.UNKNOWN, 0.5

    # ------------------------------------------------------------------ debug
    def _dump(self, img_a: np.ndarray, img_b: np.ndarray) -> Optional[str]:
        if not self.debug_dir:
            return None
        d = Path(self.debug_dir)
        d.mkdir(parents=True, exist_ok=True)
        w = max(img_a.shape[1], img_b.shape[1])
        pad = lambda im: cv2.copyMakeBorder(im, 0, 8, 0, w - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        self._n_calls += 1
        path = d / f"vlm_call_{self._n_calls:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", np.vstack([pad(img_a), pad(img_b)]))
        if ok:
            path.write_bytes(buf.tobytes())
        return str(path)


def build_heavy(cfg: Config) -> HeavyJudge:
    return VLMJudge(cfg.heavy, cfg.crop.head_ratio)
