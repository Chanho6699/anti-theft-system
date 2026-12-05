"""상위 판정(Heavy judge) 인터페이스. 1안(ReID)·2안(VLM)이 이 클래스를 구현한다."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

from ..types import HeavyResult, PersonCrop, Verdict


class HeavyJudge(ABC):
    name: str = "heavy"

    def __init__(self, params: Dict[str, Any], head_ratio: float = 0.15):
        self.params = params
        self.head_ratio = head_ratio

    def warmup(self) -> None:
        """모델 로딩/첫 실행 지연을 측정에서 빼기 위해 시작 시 1회 호출."""

    @abstractmethod
    def compare(self, owner: List[PersonCrop], taker: List[PersonCrop]) -> HeavyResult:
        """주인 crop들 vs 반출자 crop들 → THEFT / OWNER / UNKNOWN."""

    def compare_views(self, views: List[Tuple[List[PersonCrop], List[PersonCrop]]]) -> HeavyResult:
        """조합 판정: 서로 다른 crop 묶음(주인, 반출자) 여러 개를 각각 비교해 결론이 모두 같을 때만 그 결론,
        엇갈리면 UNKNOWN. 2안(VLM)은 속성 단위로 더 세밀하게 합치도록 덮어쓴다."""
        res = [self.compare(o, t) for o, t in views]
        if len(res) == 1:
            return res[0]
        verdicts = {r.verdict for r in res}
        verdict = res[0].verdict if len(verdicts) == 1 else Verdict.UNKNOWN
        detail = {"views": [{"verdict": r.verdict.value, "score": round(r.score, 4), **r.detail} for r in res]}
        return HeavyResult(verdict, sum(r.score for r in res) / len(res), sum(r.latency_ms for r in res), detail)

    def observe(self, crops: List[PersonCrop]) -> int:
        """B2(항상 전부) 실험용: 화면의 모든 사람에 대해 주기적으로 호출되는 비용. 처리한 crop 수 반환."""
        return 0

    def close(self) -> None:
        pass
