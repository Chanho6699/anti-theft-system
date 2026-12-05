"""S3 Cascade — 상위 판정을 '언제' 부를지만 다른 4개 실험군.

    B1 : 경량만 (상위 판정 호출 없음)
    P  : 경량이 애매할 때만 상위 판정 (우리 방법)
    B3 : 반출 이벤트마다 항상 상위 판정
    B2 : B3 + 게이트 없이 N초마다 모든 사람에게 상위 판정 (비용은 pipeline이 별도 집계)

상위 판정이 호출되면 그 결과를 우선한다. 상위 판정이 UNKNOWN이면 경량 판정이 명확할 때만 경량 결과를,
아니면 UNKNOWN(판정 보류)을 낸다.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from ..config import Config
from ..tracks import enhance_dark_pair, select_diverse, usable_crops
from ..types import JudgeOutcome, JudgePath, LightDecision, PersonCrop, Verdict
from .base import HeavyJudge
from .light import LightJudge

POLICIES = ("B1", "P", "B3", "B2")


class CascadeJudge:
    def __init__(self, cfg: Config, heavy: Optional[HeavyJudge]):
        self.cfg = cfg
        self.light = LightJudge(cfg.light, cfg.crop.head_ratio)
        self.heavy = heavy

    def judge(self, policy: str, owner: List[PersonCrop], taker: List[PersonCrop],
              memo: Optional[Dict[str, Any]] = None, taker_all: Optional[List[PersonCrop]] = None) -> JudgeOutcome:
        """memo: 같은 이벤트에 대해 여러 정책을 평가할 때 상위 판정 결과를 재사용(동일 입력 → 동일 결과,
        비용은 각 정책에 원래 측정값 그대로 반영).
        taker_all: 반출자 track 전체 crop — 조합 판정의 두 번째 묶음을 만들 crop이 반출 구간에 모자랄 때 사용."""
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")

        owner, taker = usable_crops(owner), usable_crops(taker)   # 들어오고 나가는 순간의 흐린·잘린 crop 제외
        t0 = time.perf_counter()
        lres = self.light.judge(owner, taker)
        light_ms = (time.perf_counter() - t0) * 1e3

        call_heavy = policy in ("B3", "B2") or (policy == "P" and lres.decision == LightDecision.AMBIGUOUS)
        if call_heavy and self.heavy is None:
            raise RuntimeError(f"policy {policy} needs a heavy judge but none is configured")

        if not call_heavy:
            if lres.decision != LightDecision.AMBIGUOUS:
                return JudgeOutcome(policy, Verdict(lres.decision.value), JudgePath.FAST, lres, None, light_ms)
            # 여기 오는 건 B1뿐: 애매해도 경량 판정으로 강제 결론
            forced = self.light.forced(lres)
            v = Verdict(forced) if forced else Verdict.UNKNOWN
            return JudgeOutcome(policy, v, JudgePath.FORCED, lres, None, light_ms)

        if memo is not None and "heavy" in memo:
            hres, heavy_ms = memo["heavy"], memo["heavy_ms"]
        else:
            t1 = time.perf_counter()
            views, gammas = [], []
            for ho, ht in self._views(owner, taker, taker_all):
                ho, ht, gamma = enhance_dark_pair(ho, ht, self.cfg.crop.dark_trigger, self.cfg.crop.dark_target)
                views.append((ho, ht)); gammas.append(gamma)
            hres = self.heavy.compare_views(views)
            if any(g != 1.0 for g in gammas):
                hres.detail["dark_gamma"] = round(gammas[0], 2)
            heavy_ms = (time.perf_counter() - t1) * 1e3
            if memo is not None:
                memo["heavy"], memo["heavy_ms"] = hres, heavy_ms

        if hres.verdict != Verdict.UNKNOWN:
            verdict = hres.verdict
        elif lres.decision != LightDecision.AMBIGUOUS:
            verdict = Verdict(lres.decision.value)
        else:
            verdict = Verdict.UNKNOWN
        return JudgeOutcome(policy, verdict, JudgePath.ESCALATE, lres, hres, light_ms, heavy_ms)

    def _views(self, owner: List[PersonCrop], taker: List[PersonCrop],
               taker_all: Optional[List[PersonCrop]]) -> List[Tuple[List[PersonCrop], List[PersonCrop]]]:
        """상위 판정에 보낼 crop 묶음들. 첫 묶음 = 기존(시간 분산 상위 품질), 두 번째 묶음 = 첫 묶음에 쓰지 않은 crop
        (반출자 쪽이 모자라면 track 전체에서). 양쪽 다 2장 이상 남을 때만 만든다."""
        k = int(self.heavy.params.get("max_crops", 4))
        n_views = int(self.heavy.params.get("views", 1))
        o1, t1 = select_diverse(owner, k), select_diverse(taker, k)
        views = [(o1, t1)]
        if n_views >= 2:
            used = {id(c) for c in o1 + t1}
            o_rest = [c for c in owner if id(c) not in used]
            t_rest = [c for c in taker if id(c) not in used]
            if len(t_rest) < 2 and taker_all:
                t_rest = [c for c in usable_crops(taker_all) if id(c) not in used and all(c.t != u.t for u in t1)]
            if len(o_rest) >= 2 and len(t_rest) >= 2:
                views.append((select_diverse(o_rest, k), select_diverse(t_rest, k)))
        return views
