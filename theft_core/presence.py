"""물체 존재도(presence) — ROI 픽셀을 3종으로 분류해 가림(occlusion)에 강한 '있음/없음' 신호를 만든다.

    물체 픽셀  : 현재 색이 '물체가 놓인 모습(template)'과 가깝다
    배경 픽셀  : 현재 색이 '빈 책상(background)'과 가깝다
    가림 픽셀  : 둘 다 아님 (손·몸·그림자) → 판단에서 제외

    present  = 물체 픽셀 / (물체 + 배경 픽셀)       (가려지지 않은 부분만으로 계산)
    coverage = (물체 + 배경 픽셀) / 판별 가능 픽셀   (얼마나 보이는가)

판별 가능 픽셀 = template과 background의 색이 충분히 다른 픽셀 (= 실제 물체 영역).
사람 bbox가 필요 없어서 손이 물건을 쥐는 순간처럼 부분적으로 가려진 경우에도 동작한다.

- 오프라인 자동 라벨링(datatools/autolabel.py): 원본 해상도, 클립 전체를 보고 반출 시각을 찾는다
- 실시간 반출 시각 보정(OnlineTakeTimer): S0 해상도, 반출 확정 시점까지의 프레임만 써서 FSM 시각을 고친다
  (몸·가방이 물건 자리를 덮는 동안 FSM의 전경 비율이 '있음'으로 남아 시각이 늦어지는 문제 대책)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .types import Box


def _lab(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 0.5  # 밝기(L)는 노출·그림자에 흔들리므로 가중치를 낮춘다
    return lab


@dataclass
class PresenceSample:
    present: float   # 0~1, NaN이면 판단 불가
    coverage: float  # 0~1


class ObjectPresence:
    def __init__(self, roi: Box, frame_w: int, frame_h: int, disc_thresh: float = 14.0,
                 match_thresh: float = 12.0, blur: int = 3):
        x1, y1, x2, y2 = [int(round(v)) for v in roi]
        self.x1, self.y1 = max(0, x1), max(0, y1)
        self.x2, self.y2 = min(frame_w, x2), min(frame_h, y2)
        self.disc_thresh, self.match_thresh, self.blur = disc_thresh, match_thresh, blur | 1
        self.bg: Optional[np.ndarray] = None
        self.obj: Optional[np.ndarray] = None
        self.disc: Optional[np.ndarray] = None
        self.ring: Optional[np.ndarray] = None
        self._bg_gray: Optional[np.ndarray] = None

    def crop(self, frame: np.ndarray) -> np.ndarray:
        c = frame[self.y1:self.y2, self.x1:self.x2]
        return cv2.GaussianBlur(c, (self.blur, self.blur), 0)

    def _core_mask(self, shape, core: Optional[Box]) -> np.ndarray:
        m = np.zeros(shape[:2], np.uint8)
        if core is None:
            m[:] = 1
            return m
        cx1, cy1 = max(0, int(core[0]) - self.x1), max(0, int(core[1]) - self.y1)
        cx2, cy2 = max(0, int(core[2]) - self.x1), max(0, int(core[3]) - self.y1)
        m[cy1:cy2, cx1:cx2] = 1
        return m

    def _normalize(self, crop: np.ndarray) -> np.ndarray:
        """자동노출 보정: 물체 bbox 바깥 테두리(ring)의 책상 밝기를 빈 책상 기준에 맞춘다.
        ring 중 사람·손에 가려진 픽셀은 밝기 비율이 크게 벗어나므로 [0.6, 1.7] 범위만 사용."""
        if self.ring is None or self._bg_gray is None:
            return crop
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)[self.ring] + 1.0
        ratio = (self._bg_gray[self.ring] + 1.0) / g
        ratio = ratio[(ratio > 0.6) & (ratio < 1.7)]
        if ratio.size < 20:
            return crop
        gain = float(np.median(ratio))
        return crop if abs(gain - 1.0) < 0.01 else cv2.convertScaleAbs(crop, alpha=gain)

    def fit(self, bg_crops: Sequence[np.ndarray], obj_crops: Sequence[np.ndarray],
            core: Optional[Box] = None) -> int:
        """빈 책상 crop들과 물체가 놓인 crop들(각각 중앙값)로 기준을 만든다. 판별 가능 픽셀 수 반환.

        core: 물체 자체의 bbox(원본 좌표).
          - core 바깥(ROI 테두리) = 밝기 보정용 ring
          - 판별 마스크는 core 안에서 core와 겹치는 연결 영역만 → 주변 책상의 밝기 변화가 섞이지 않게
        """
        bg_med = np.median(np.stack(bg_crops), axis=0).astype(np.uint8)
        core_mask = self._core_mask(bg_med.shape, core)
        self._bg_gray = cv2.cvtColor(bg_med, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ring = cv2.erode(1 - core_mask, np.ones((3, 3), np.uint8)).astype(bool) if core is not None else None
        self.ring = ring if ring is not None and ring.sum() >= 50 else None
        self.bg = _lab(bg_med)
        obj_med = np.median(np.stack([self._normalize(c) for c in obj_crops]), axis=0).astype(np.uint8)
        self.obj = _lab(obj_med)
        disc = (np.linalg.norm(self.obj - self.bg, axis=2) > self.disc_thresh).astype(np.uint8)
        disc = cv2.morphologyEx(disc, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if core is not None:
            n, labels = cv2.connectedComponents(disc)
            keep = [i for i in range(1, n) if (core_mask[labels == i]).any()]
            disc = np.isin(labels, keep).astype(np.uint8) & core_mask
        self.disc = disc.astype(bool)
        return int(self.disc.sum())

    def measure(self, frame: np.ndarray) -> PresenceSample:
        return self.measure_crop(self.crop(frame))

    def measure_crop(self, crop: np.ndarray) -> PresenceSample:
        """crop()으로 잘라 둔 ROI 이미지를 측정 (프레임을 다시 읽지 않고 시계열을 만들 때)."""
        cur = _lab(self._normalize(crop))
        d_obj = np.linalg.norm(cur - self.obj, axis=2)[self.disc]
        d_bg = np.linalg.norm(cur - self.bg, axis=2)[self.disc]
        is_obj = (d_obj < self.match_thresh) & (d_obj < d_bg)
        is_bg = (d_bg < self.match_thresh) & (d_bg <= d_obj)
        n_obj, n_bg, n = int(is_obj.sum()), int(is_bg.sum()), max(1, int(self.disc.sum()))
        if n_obj + n_bg == 0:
            return PresenceSample(float("nan"), 0.0)
        return PresenceSample(n_obj / (n_obj + n_bg), (n_obj + n_bg) / n)


@dataclass
class TakeEstimate:
    t_take: Optional[float]      # 마지막으로 제자리에 보인 시각 (= 들리는 순간)
    t_absent: Optional[float]    # 처음으로 '확실히 없음'이 보인 시각
    final_absent: bool           # 클립 끝까지 사라진 상태인가 (반출 확정)
    gap: Optional[float]         # t_absent - 마지막으로 보인 시각 (가림 때문에 안 보인 구간 길이)
    t_last_seen: Optional[float] = None   # 물체가 제자리에 보인 마지막 시각
    t_raw: Optional[float] = None         # 가림 규칙 적용 전 추정 (present가 0.5 아래로 떨어진 순간)


def estimate_take(times: List[float], samples: List[PresenceSample], present_hi: float = 0.6,
                  absent_lo: float = 0.3, min_cov_present: float = 0.03, min_cov_absent: float = 0.3,
                  min_gone_frames: int = 5, occluded_gap_sec: float = 1.0,
                  occluded_shift_sec: float = 0.5) -> TakeEstimate:
    """존재도 시계열 → 최종 반출 시각.

    last_seen = 클립 전체에서 물체가 제자리에 '보인' 마지막 프레임. 그 뒤에 '확실히 없음' 프레임이 충분하면
    → 물체는 그 뒤로 다시 나타나지 않았으므로 반출 확정. 들었다 제자리에 놓은 경우(N2)는 last_seen이 되돌린 뒤로
    밀리고 그 뒤에 '없음'이 없으므로 반출로 잡히지 않는다.

    '보임'은 아주 일부(coverage ≥ 3%)만 보여도 인정한다 — 손이 물건을 쥐고 있는 동안에도 보이는 부분은 여전히
    물체와 일치하기 때문 (실측: 쥐는 동안 coverage 0.03~0.3, present 1.0). '없음'은 충분히 보일 때만 인정한다.
    t_take = last_seen 이후 present가 처음 0.5 아래로 내려간 순간 (들리는 순간).
    """
    seen = [s.coverage >= min_cov_present and s.present >= present_hi for s in samples]
    gone = [s.coverage >= min_cov_absent and s.present <= absent_lo for s in samples]
    last_seen = max((i for i, v in enumerate(seen) if v), default=None)
    if last_seen is None:
        return TakeEstimate(None, None, False, None)
    after = [i for i in range(last_seen + 1, len(samples)) if gone[i]]
    if len(after) < min_gone_frames:  # 끝까지 남아 있음 (또는 가려진 채 종료 → 판단 불가)
        return TakeEstimate(None, None, False, None)
    dt = times[1] - times[0] if len(times) > 1 else 0.0
    cross = next((k for k in range(last_seen + 1, after[0] + 1)
                  if samples[k].present == samples[k].present and samples[k].present < 0.5), None)
    # present가 0.5 아래로 떨어진 프레임 직전 (없으면 마지막으로 보인 프레임 직후)
    t_take = times[cross] - 0.5 * dt if cross is not None else times[last_seen] + 0.5 * dt
    # 완전히 가려진 구간(판단 불가)이 길면 그 끝은 '반출자가 비킨 시각'일 뿐이다. 실제 반출은 보통 다가와 가리자마자
    # 집고 몸으로 가린 채 떠나므로 가림 시작 직후로 추정한다 (±1초 채점 기준에서 기대 오차 최소).
    t_raw = t_take
    if t_take - times[last_seen] > occluded_gap_sec:
        t_take = times[last_seen] + occluded_shift_sec
    return TakeEstimate(t_take, times[after[0]], True, times[after[0]] - times[last_seen], times[last_seen], t_raw)


class OnlineTakeTimer:
    """실시간용 반출 시각 보정 ('물체 존재 인증' — 템플릿 등록 + 존재 확인, dual-background 계열 연구의 방식).

    FSM은 '전경 비율'로 있음/없음을 본다 → 반출자의 몸·가방이 물건 자리를 오래 가리면 그 픽셀도 전경이라
    '있음'으로 착각해 반출 시각이 늦어진다. 여기서는 물건 자리 픽셀을 물체/빈 책상/가림 3종으로 분류해
    '들리는 순간'을 다시 찾는다. 반출 확정 시점까지 본 프레임만 쓰므로 실시간에서도 그대로 동작한다.

    작업 해상도(S0, 가로 320)에서 동작: 빈 책상 = S0의 사람 제외 기준 화면, 물체 템플릿 = 놓임 확정 직후 프레임
    (확정 조건상 주변에 사람이 없음). 프레임마다 ROI 조각(수백 픽셀)만 저장한다.
    """

    OBJ_SEC = 1.0          # 놓임 확정 후 이 시간 동안의 프레임 = 물체 템플릿

    def __init__(self, obj_box_small: Box, roi_pad: float, bg_small: np.ndarray, t_placed: float):
        x1, y1, x2, y2 = obj_box_small
        w, h = x2 - x1, y2 - y1
        p = max(roi_pad, 0.5)                  # 밝기 보정용 테두리(ring)가 충분하도록 최소 0.5
        roi = (x1 - w * p, y1 - h * p, x2 + w * p, y2 + h * p)
        H, W = bg_small.shape[:2]
        self.pres = ObjectPresence(roi, W, H, blur=1)
        self.core = obj_box_small
        self.bg = self.pres.crop(bg_small)
        self.t_placed = t_placed
        self.times: List[float] = []
        self.crops: List[np.ndarray] = []
        self._fitted = False

    def add(self, t: float, small_bgr: np.ndarray) -> None:
        self.times.append(t)
        self.crops.append(self.pres.crop(small_bgr).copy())

    def estimate(self) -> Optional[TakeEstimate]:
        """지금까지의 시계열로 반출 시각 추정. 판별 불가(물체가 책상과 색이 비슷 등)면 None."""
        if not self._fitted:
            obj = [c for t, c in zip(self.times, self.crops) if t <= self.t_placed + self.OBJ_SEC]
            if len(obj) < 3 or self.pres.fit([self.bg], obj, self.core) < 20:
                return None
            self._fitted = True
        samples = [self.pres.measure_crop(c) for c in self.crops]
        est = estimate_take(self.times, samples)
        return est if est.final_absent else None
