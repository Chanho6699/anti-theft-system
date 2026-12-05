"""S3 경량 판정 — 상의/하의 옷 색 히스토그램 비교 (CPU, 수 ms).

특징: crop마다 머리 제외 몸통을 상의/하의로 나누고,
      유채색 픽셀은 H×S 2D 히스토그램, 무채색(검정/흰/회색) 픽셀은 V 히스토그램에 넣는다.
      bbox 안의 배경 픽셀은 S0 전경 마스크로 제외한다.
거리: 여러 프레임 평균 히스토그램 사이 Bhattacharyya 거리 (0 = 같음, 1 = 완전히 다름)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import LightCfg
from ..tracks import body_region
from ..types import LightDecision, LightResult, PersonCrop

PARTS = ("upper", "lower")


class LightJudge:
    def __init__(self, cfg: LightCfg, head_ratio: float):
        self.cfg = cfg
        self.head_ratio = head_ratio

    # ------------------------------------------------------------------ features
    def part_hists(self, crop: PersonCrop) -> Dict[str, Tuple[np.ndarray, float]]:
        """{part: (정규화 히스토그램, 무채색 비율)}"""
        cfg = self.cfg
        y0, y1 = body_region(crop, self.head_ratio)
        ys = y0 + int(round((y1 - y0) * cfg.upper_split))
        hsv = cv2.cvtColor(crop.image, cv2.COLOR_BGR2HSV)
        out = {}
        for part, (a, b) in zip(PARTS, ((y0, ys), (ys, y1))):
            if b - a < 4:
                continue
            region = hsv[a:b]
            sel = np.ones(region.shape[:2], bool)
            if cfg.use_fg_mask and crop.mask is not None:
                m = crop.mask[a:b] > 0
                if m.mean() > 0.2:           # 마스크가 너무 작으면 신뢰하지 않음
                    sel = m
            px = region[sel]
            if len(px) < 30:
                continue
            out[part] = self._hist(px)
        return out

    def _hist(self, px: np.ndarray) -> Tuple[np.ndarray, float]:
        cfg = self.cfg
        h, s, v = px[:, 0].astype(np.int32), px[:, 1].astype(np.int32), px[:, 2].astype(np.int32)
        achrom = (s < cfg.achromatic_s) | (v < cfg.achromatic_v)
        hb = np.minimum(h * cfg.h_bins // 180, cfg.h_bins - 1)
        sb = np.minimum(s * cfg.s_bins // 256, cfg.s_bins - 1)
        # 밝기 칸은 어두운 쪽을 잘게 (v^gamma 간격): 조명이 약하면 검정(4)과 어두운 갈색(31)이 같은 칸에 들어가는 문제 대책
        vb = np.minimum((((v / 255.0) ** cfg.v_gamma) * cfg.v_bins).astype(np.int32), cfg.v_bins - 1)
        chrom_hist = np.bincount((hb * cfg.s_bins + sb)[~achrom], minlength=cfg.h_bins * cfg.s_bins)
        achrom_hist = np.bincount(vb[achrom], minlength=cfg.v_bins)
        hist = np.concatenate([chrom_hist, achrom_hist]).astype(np.float64)
        hist /= max(hist.sum(), 1.0)
        return hist, float(achrom.mean())

    @staticmethod
    def bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
        bc = float(np.sum(np.sqrt(p * q)))
        return float(np.sqrt(max(0.0, 1.0 - bc)))

    def _gallery(self, crops: List[PersonCrop]):
        acc: Dict[str, List[Tuple[np.ndarray, float]]] = {p: [] for p in PARTS}
        for c in crops:
            for part, v in self.part_hists(c).items():
                acc[part].append(v)
        out = {}
        for part, vals in acc.items():
            if vals:
                h = np.mean([v[0] for v in vals], axis=0)
                out[part] = (h / max(h.sum(), 1e-9), float(np.mean([v[1] for v in vals])))
        return out

    # ------------------------------------------------------------------ decision
    def judge(self, owner: List[PersonCrop], taker: List[PersonCrop]) -> LightResult:
        cfg = self.cfg
        flags: List[str] = []
        if len(owner) < cfg.min_crops or len(taker) < cfg.min_crops:
            flags.append("few_crops")
        # 옆 잘림(몸 일부만 보임)만 문제로 본다. 아래 잘림은 카메라 구도 탓이며 양쪽이 같은 조건이라 비교 가능
        trunc = np.mean([c.truncated_side for c in owner + taker]) if owner + taker else 1.0
        if trunc >= cfg.max_truncated:
            flags.append("truncated")

        go, gt = self._gallery(owner), self._gallery(taker)
        dist, parts, achrom = self._distance(go, gt)
        if not parts:
            return LightResult(float("nan"), LightDecision.AMBIGUOUS, parts, flags + ["no_features"])
        dark = bool(achrom) and min(achrom) >= cfg.max_achromatic
        if dark:
            flags.append("dark")

        # 조합 판정: 앞/뒤 절반 crop끼리의 거리까지 모두 같은 쪽이어야 바로 결론
        lo = hi = dist
        spread = None
        if cfg.ensemble:
            subs = [self._distance(self._gallery(a), self._gallery(b))[0]
                    for a in self._halves(owner) for b in self._halves(taker)]
            subs = [d for d in subs if d == d]
            if subs:
                lo, hi = min(subs + [dist]), max(subs + [dist])
                spread = (round(lo, 4), round(hi, 4))

        if "few_crops" in flags or "truncated" in flags:
            decision = LightDecision.AMBIGUOUS
        elif lo >= cfg.t_high:
            decision = LightDecision.THEFT
        elif hi < cfg.t_low and not dark:
            decision = LightDecision.OWNER
        else:
            decision = LightDecision.AMBIGUOUS
        if decision == LightDecision.AMBIGUOUS and (dist >= cfg.t_high or (dist < cfg.t_low and not dark)) \
                and "few_crops" not in flags and "truncated" not in flags:
            flags.append("unstable")          # 전체 평균으로는 결론이지만 crop 조합에 따라 갈림
        return LightResult(float(dist), decision, parts, flags, spread)

    def _distance(self, go, gt):
        parts: Dict[str, float] = {}
        achrom: List[float] = []
        for part in PARTS:
            if part in go and part in gt:
                parts[part] = self.bhattacharyya(go[part][0], gt[part][0])
                achrom.append(min(go[part][1], gt[part][1]))
        if not parts:
            return float("nan"), parts, achrom
        w = {"upper": self.cfg.upper_weight, "lower": 1.0 - self.cfg.upper_weight}
        return sum(parts[p] * w[p] for p in parts) / sum(w[p] for p in parts), parts, achrom

    def _halves(self, crops: List[PersonCrop]) -> List[List[PersonCrop]]:
        """시간순 앞/뒤 절반 (보는 방향·자세가 달라지는 단위). 한쪽이 min_crops 미만이면 나누지 않음."""
        cs = sorted(crops, key=lambda c: c.t)
        m = len(cs) // 2
        if m < self.cfg.min_crops:
            return [cs]
        return [cs[:m], cs[m:]]

    def forced(self, res: LightResult) -> Optional[str]:
        """B1용: 애매해도 결론을 내야 할 때 — 애매 구간 중앙값 기준."""
        if res.distance != res.distance:  # NaN
            return None
        mid = 0.5 * (self.cfg.t_low + self.cfg.t_high)
        return "THEFT" if res.distance >= mid else "OWNER"
