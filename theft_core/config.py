"""설정 로딩.

- 모든 임계값은 여기의 dataclass 기본값 → 안별 config.yaml → CLI `--set a.b=c` 순서로 덮어쓴다.
- 환경 의존 값(물건 위치·종류 등)은 절대 넣지 않는다. 면적/거리는 모두 화면 대비 비율이다.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class VideoCfg:
    work_width: int = 320          # S0 처리 해상도(가로). 세로는 비율 유지
    bg_init_sec: float = 2.0       # 시작 N초 중앙값 = 빈 화면 기준 (픽셀마다 사람이 닿기 전 프레임만)
    bg_learn_sec: float = 1.0      # 시작부터 사람에 가려졌던 픽셀: 사람 없이 이만큼 정지하면 기준으로 채택
    max_seconds: float = 0.0       # 0이면 끝까지


@dataclass
class ChangeCfg:
    blur_ksize: int = 5
    diff_thresh: int = 28          # 기준 화면 대비 밝기 차 임계값 (0~255)
    motion_thresh: int = 18        # 직전 프레임 대비 움직임 임계값
    morph_ksize: int = 3
    gain_compensation: bool = True # 전역 밝기 변화 보정
    shadow_suppress: bool = True
    shadow_ratio_lo: float = 0.45  # 그림자: 기준 대비 밝기 비율 범위
    shadow_ratio_hi: float = 0.95
    shadow_chroma_thresh: float = 0.04
    chroma_thresh: float = 8.0     # 기준 화면 대비 색(Lab a,b) 차이 임계값. 밝기가 비슷한 물체(흰 책상 위 연보라 필통) 대책.
                                   # 0이면 끔. 그림자는 색이 그대로라 이 기준으로는 잡히지 않는다
    chroma_min_l: int = 40         # 이보다 어두운 픽셀(L, 0~255)은 색 값이 잡음이라 색 기준에서 제외


@dataclass
class DetectorCfg:
    backend: str = "ultralytics"   # ultralytics | cache
    model: str = "yolo11n.pt"      # Jetson: yolo11n.engine (TensorRT FP16)
    imgsz: Any = 640               # int 또는 [h, w]. 16:9 영상은 [384, 640] (정사각형 640은 40%가 여백 계산)
    conf: float = 0.35
    iou: float = 0.5
    tracker: str = "bytetrack.yaml"
    device: Optional[str] = None
    half: bool = True
    cache_dir: str = "cache/tracks"


@dataclass
class GateCfg:
    enabled: bool = True           # False = 매 프레임 YOLO (ablation: 게이트 끔)
    motion_wake_ratio: float = 0.002  # 움직임 픽셀 비율이 이 이상이면 S1 실행
    heartbeat_frames: int = 15     # 움직임이 없어도 최소 N프레임마다 1회 실행
    active_stride: int = 2         # 사람이 보이는 동안 실행 간격
    init_stride: int = 3           # 기준 화면 수집 중 실행 간격 (사람이 처음부터 있을 수 있음)


@dataclass
class ObjectCfg:
    stable_sec: float = 1.5        # 이 시간 이상 변하지 않고 남아 있으면 '놓인 물체'
    min_area_ratio: float = 0.0004 # 화면 대비 최소 면적
    max_area_ratio: float = 0.12
    reject_border: bool = True     # 화면 경계에 닿는 후보는 물체로 보지 않음
    isolation_ratio: float = 0.05  # 후보 주변 (대각선 × 이 비율) 안에 사람이 있으면 확정 보류
    person_margin: float = 0.04    # 사람 bbox를 화면 대각선 대비 이만큼 넓혀 마스킹
    roi_pad: float = 0.25          # ROI = 물체 bbox를 이 비율만큼 확장
    present_ratio: float = 0.40    # 물체 마스크 중 전경 비율 ≥ → 있음
    absent_ratio: float = 0.15     # ≤ → 없음 (사이 값 = 판단 보류)
    min_visible_ratio: float = 0.5 # 사람에 가려지지 않은 부분이 이보다 적으면 '가림'


@dataclass
class FsmCfg:
    debounce_sec: float = 1.5      # 사라짐 확정 시간 (ablation 대상)
    away_dist_ratio: float = 0.20  # 주인-ROI 거리(대각선 비율)가 이보다 크면 이탈
    away_sec: float = 1.0
    reappear_sec: float = 1.0      # TAKEN 후 물체가 이만큼 다시 보이면 반출 취소 (N2)
    refine_delay_sec: float = 1.0  # 주인 이탈 후 이만큼 지나 물체 영역을 '정지한 채 남은 픽셀'로 보정 (그림자 등 제외)
    moved_back_dist: float = 2.0   # TAKEN 후 원래 물체 크기 × 이 거리 안에 비슷한 크기의 정지 물체가 생기면 '옮겨서 되돌려 놓음'
    owner_search_sec: float = 3.0  # 물체 등장 전후 이 구간에서 가장 가까운 사람 = 주인
    owner_max_dist: float = 0.15   # 주인 후보는 ROI에서 (화면 대각선 × 이 비율) 안까지 접근했어야 함.
                                   # 아무도 접근하지 않았으면 '사람 없이 생긴 변화'(조명·화면 끝에 걸친 몸 등) → 배경으로 흡수
    taker_window_sec: float = 3.0  # 반출 직전 이 구간 ~ 확정 시점의 반출자 crop 사용
    take_time_mode: str = "midpoint"  # last_seen | first_absent | midpoint
    refine_take_time: bool = True  # 반출 확정 시 물체 존재 인증(물체/빈 책상/가림 분류)으로 반출 시각 보정 (ablation 대상)
    refine_override_sec: float = 1.0  # 존재 인증의 '마지막으로 보임'이 FSM보다 이만큼 넘게 앞설 때만 보정 값 사용
    track_gap_sec: float = 1.0     # 주인 track이 이보다 오래 끊긴 적 없이 이어져야 '같은 track = 주인'으로 인정
    end_min_absent_sec: float = 0.5   # 클립이 debounce 전에 끝나도 이만큼 사라져 있었으면 반출 확정


@dataclass
class CropCfg:
    every_n_runs: int = 2          # S1이 N번 실행될 때마다 crop 1장 저장
    max_per_track: int = 40        # 초과 시 시간 간격을 유지하며 절반으로 솎음
    out_height: int = 256
    head_ratio: float = 0.15       # bbox 상단이 화면 안이면 위 15%(머리)를 판정에서 제외
    edge_margin_px: int = 6        # 화면 경계에 닿으면 잘린 것으로 간주
    min_height_ratio: float = 0.15 # 화면 높이 대비 이보다 작은 bbox는 저장 안 함
    dark_trigger: int = 60         # 주인+반출자 crop의 몸 밝기 중앙값(V)이 이보다 낮으면 상위 판정 전에 밝기 보정
    dark_target: float = 0.45      # 보정 후 몸 밝기 중앙값 목표 (0~1)


@dataclass
class LightCfg:
    h_bins: int = 16
    s_bins: int = 4
    v_bins: int = 8
    v_gamma: float = 0.4           # 무채색 밝기 칸 간격 (1.0 = 균등, 작을수록 어두운 쪽을 잘게)
    achromatic_s: int = 45         # S가 이보다 낮으면 무채색(검정/흰/회색)으로 처리
    achromatic_v: int = 45         # V가 이보다 낮으면 무채색
    upper_split: float = 0.5       # 몸통 영역 중 위쪽 비율 = 상의
    use_fg_mask: bool = True       # bbox 안의 배경 픽셀 제외
    upper_weight: float = 0.6      # 상의 가중치 (하의 = 1 - upper_weight)
    # 애매 구간 [t_low, t_high]. t_low를 작게 두는 이유: '색이 같다'는 같은 사람의 증거가 약하다
    # (T2~T4는 색이 같은 도난). 반면 '색이 확연히 다르다'는 다른 사람의 강한 증거 → 비대칭 게이트.
    t_low: float = 0.12            # 거리 < t_low → 바로 OWNER
    t_high: float = 0.52           # 거리 ≥ t_high → 바로 THEFT. 실측(35클립): 같은 사람(N1, 다른 방향·조명)
                                   # 최대 0.495(c028) / 색이 다른 도난 최소 0.57(c017, crop 조합을 바꿔도 0.54 이상)
                                   # → 0.52. 올리면 상위 판정으로 넘어갈 뿐이라(결론이 공격적으로 바뀌지 않음) 위험이 작다
    min_crops: int = 2
    max_achromatic: float = 0.85   # 양쪽 모두 무채색 비율이 이 이상이면 OWNER로 확정 금지 (어두운 옷)
    max_truncated: float = 0.7     # 잘린 crop 비율이 이 이상이면 '애매'
    # 조합 판정(경량): 주인·반출자 crop을 시간상 앞/뒤 절반으로 나눈 4조합의 거리가 모두 같은 쪽일 때만 바로 결론.
    # 실험 결과 채택 안 함(False): THEFT 쪽은 35클립에서 한 번도 결론을 바꾸지 않았고(c028은 t_high로 해결),
    # OWNER 쪽은 교수님 주인 회수 영상(0.107 → 조합 최대 0.16)과 c014 중간 반출을 상위 판정으로 넘겨 오히려 나빠짐
    ensemble: bool = False


@dataclass
class CascadeCfg:
    policies: List[str] = field(default_factory=lambda: ["B1", "P", "B3"])
    b2_interval_sec: float = 1.0   # B2: N초마다 화면의 모든 사람에 상위 판정 호출


@dataclass
class ScoreCfg:
    t_tol: float = 1.0             # THEFT 시각 허용 오차(초)
    correct: float = 1.0
    unknown: float = 0.5
    false_alarm: float = 0.0       # OWNER 클립에 THEFT
    miss: float = -0.5             # THEFT 클립에 OWNER (더 큰 감점)
    wrong_time: float = 0.0        # THEFT 맞췄지만 시각이 ±t_tol 밖


@dataclass
class OutputCfg:
    dir: str = "outputs"
    save_video: bool = False
    save_crops: bool = False


@dataclass
class Config:
    video: VideoCfg = field(default_factory=VideoCfg)
    change: ChangeCfg = field(default_factory=ChangeCfg)
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    gate: GateCfg = field(default_factory=GateCfg)
    object: ObjectCfg = field(default_factory=ObjectCfg)
    fsm: FsmCfg = field(default_factory=FsmCfg)
    crop: CropCfg = field(default_factory=CropCfg)
    light: LightCfg = field(default_factory=LightCfg)
    cascade: CascadeCfg = field(default_factory=CascadeCfg)
    score: ScoreCfg = field(default_factory=ScoreCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    heavy: Dict[str, Any] = field(default_factory=dict)  # 안(plan)별 상위 판정 설정 — 해석은 각 안이 담당

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: Optional[Path] = None, overrides: Optional[List[str]] = None) -> "Config":
        data: Dict[str, Any] = {}
        if path is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        cfg = _from_dict(cls, data)
        for ov in overrides or []:
            cfg.set(ov)
        return cfg

    def set(self, assignment: str) -> None:
        """`a.b=c` 형식의 덮어쓰기. 기존 값의 타입에 맞춰 변환한다."""
        if "=" not in assignment:
            raise ValueError(f"override must be key=value: {assignment!r}")
        key, raw = assignment.split("=", 1)
        parts = key.strip().split(".")
        obj: Any = self
        for p in parts[:-1]:
            obj = obj[p] if isinstance(obj, dict) else getattr(obj, p)
        last = parts[-1]
        if isinstance(obj, dict):
            obj[last] = yaml.safe_load(raw)
            return
        if not hasattr(obj, last):
            raise KeyError(f"unknown config key: {key}")
        obj_val = getattr(obj, last)
        setattr(obj, last, _coerce(raw, obj_val))

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def copy(self) -> "Config":
        return copy.deepcopy(self)


def _coerce(raw: str, current: Any) -> Any:
    val = yaml.safe_load(raw)
    if isinstance(val, list):
        return val
    if isinstance(current, bool):
        return bool(val)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(val)
    if isinstance(current, float):
        return float(val)
    if isinstance(current, list) and isinstance(val, str):
        return [v.strip() for v in val.split(",") if v.strip()]
    return val


def _from_dict(cls, data: Dict[str, Any]):
    if not dataclasses.is_dataclass(cls):
        return data
    kwargs = {}
    names = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in (data or {}).items():
        if k not in names:
            raise KeyError(f"unknown config key '{k}' in section {cls.__name__}")
        sub = _SECTION_TYPES.get(k) if cls is Config else None
        kwargs[k] = _from_dict(sub, v) if sub is not None else v
    return cls(**kwargs)


_SECTION_TYPES = {
    "video": VideoCfg, "change": ChangeCfg, "detector": DetectorCfg, "gate": GateCfg,
    "object": ObjectCfg, "fsm": FsmCfg, "crop": CropCfg, "light": LightCfg,
    "cascade": CascadeCfg, "score": ScoreCfg, "output": OutputCfg,
}
