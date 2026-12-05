"""파이프라인 전 단계가 공유하는 데이터 타입."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Box = Tuple[float, float, float, float]  # (x1, y1, x2, y2), 원본 해상도 픽셀 좌표


class Verdict(str, Enum):
    THEFT = "THEFT"
    OWNER = "OWNER"
    UNKNOWN = "UNKNOWN"


class LightDecision(str, Enum):
    THEFT = "THEFT"
    OWNER = "OWNER"
    AMBIGUOUS = "AMBIGUOUS"


class JudgePath(str, Enum):
    """판정 경로 — 보고서/데모 화면의 '바로 결론 / 상위 판정 / 보류' 표시용."""
    FAST = "fast"            # 경량 판정만으로 결론
    ESCALATE = "escalate"    # 상위 판정 호출
    FORCED = "light_forced"  # B1: 애매하지만 경량 판정으로 강제 결론
    TRACK = "track"          # 주인 track이 끊기지 않고 직접 가져감
    NO_OWNER = "no_owner"    # 주인 등록 실패
    NO_EVENT = "no_event"    # 반출 없음 → OWNER


class FsmState(str, Enum):
    INIT = "INIT"            # 기준 화면 수집 중
    EMPTY = "EMPTY"
    PLACED = "PLACED"
    OWNER_AWAY = "OWNER_AWAY"
    TAKEN = "TAKEN"


@dataclass
class Detection:
    track_id: int
    box: Box
    conf: float


@dataclass
class PersonCrop:
    track_id: int
    t: float
    frame_idx: int
    image: np.ndarray                   # BGR, 높이 = crop.out_height
    mask: Optional[np.ndarray]          # 같은 크기 uint8 (255 = 전경/사람)
    box: Box
    truncated_top: bool
    truncated_bottom: bool
    truncated_side: bool
    quality: float
    sharpness: float = 0.0              # 라플라시안 분산 (흔들림이 클수록 작음)

    @property
    def truncated(self) -> bool:
        return self.truncated_top or self.truncated_bottom or self.truncated_side


@dataclass
class LightResult:
    distance: float
    decision: LightDecision
    parts: Dict[str, float] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)
    spread: Optional[Tuple[float, float]] = None   # 조합 판정: crop 부분집합별 거리의 (최소, 최대)


@dataclass
class HeavyResult:
    verdict: Verdict
    score: float
    latency_ms: float
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeOutcome:
    policy: str
    verdict: Verdict
    path: JudgePath
    light: Optional[LightResult] = None
    heavy: Optional[HeavyResult] = None
    light_ms: float = 0.0
    heavy_ms: float = 0.0

    @property
    def heavy_called(self) -> bool:
        return self.heavy is not None


@dataclass
class TakeEvent:
    """S2가 확정한 반출 이벤트 + 정책별 판정 결과."""
    t_take: float                 # 추정 반출 시각(초)
    t_confirm: float              # debounce 후 확정된 시각
    owner_id: Optional[int]
    taker_id: Optional[int]
    same_track: bool
    cancelled: bool = False       # N2: 다시 제자리에 놓임
    outcomes: Dict[str, JudgeOutcome] = field(default_factory=dict)


@dataclass
class FsmEvent:
    kind: str                     # placed | owner_away | taken | returned
    t: float
    data: Dict[str, Any] = field(default_factory=dict)
