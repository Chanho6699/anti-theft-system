"""물체 상태 판단 — 물건 종류/위치를 코드에 넣지 않고 '빈 화면 대비 새로 생겨 머무는 것'을 찾는다.

StaticObjectFinder : 전경 중 사람 영역을 뺀 픽셀이 stable_sec 이상 유지되면 정지 물체 후보
ObjectMonitor      : 확정된 물체 마스크 위치에서 있음/없음/가림 상태를 매 프레임 관측
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from . import geometry as G
from .config import ObjectCfg
from .types import Box


@dataclass
class ObjectCandidate:
    box_small: Box            # 작업 해상도 bbox
    mask_small: np.ndarray    # 작업 해상도 전체 크기 마스크 (uint8 0/255)
    area_ratio: float
    t_appear: float           # 처음 정지하기 시작한 추정 시각


class StaticObjectFinder:
    """픽셀마다 '연속으로 전경이 된 시작 시각'을 기록 → 처리 fps와 무관하게 stable_sec 판정 (라이브에서도 동일)."""

    def __init__(self, cfg: ObjectCfg, work_hw):
        self.cfg = cfg
        self.h, self.w = work_hw
        self.since = np.full(work_hw, np.inf, np.float32)  # inf = 현재 전경 아님

    def reset(self) -> None:
        self.since[:] = np.inf

    def record(self, fg_mask: np.ndarray, person_mask: np.ndarray, t: float) -> np.ndarray:
        """픽셀별 '연속으로 전경이 된 시작 시각'만 갱신 (후보 탐색 없음, 가벼움). 사람이 없는 픽셀 마스크 반환."""
        fg = fg_mask > 0
        free = ~(person_mask > 0)
        # 사람에 가려진 픽셀은 기록 유지, 그 외: 전경이면 (처음이면) 지금 시각 기록, 전경이 아니면 초기화
        self.since[free & ~fg] = np.inf
        self.since[free & fg & np.isinf(self.since)] = t
        return free

    def update(self, fg_mask: np.ndarray, person_mask: np.ndarray, t: float) -> Optional[ObjectCandidate]:
        free = self.record(fg_mask, person_mask, t)

        static = (((t - self.since) >= self.cfg.stable_sec) & free).astype(np.uint8)
        if not static.any():
            return None
        n, labels, stats, _ = cv2.connectedComponentsWithStats(static, connectivity=8)
        total = float(self.h * self.w)
        best = None
        for i in range(1, n):
            x, y, bw, bh, a = stats[i]
            ar = a / total
            if ar < self.cfg.min_area_ratio or ar > self.cfg.max_area_ratio:
                continue
            fill = a / float(max(1, bw * bh))
            if fill < 0.2:      # 가늘고 긴 잡음(테두리 그림자 등) 제외
                continue
            if self.cfg.reject_border and (x <= 0 or y <= 0 or x + bw >= self.w or y + bh >= self.h):
                continue        # 화면 경계에 걸친 영역 = 잘린 사람/조명 변화일 가능성이 큼 (놓인 물건은 화면 안에 있음)
            if self._near_person((x, y, x + bw, y + bh), person_mask):
                continue        # 사람이 곁에 있는 동안은 확정 보류 — 반사·그림자·자동노출 변화는 사람이 떠나면 사라진다
            if best is None or a > best[1]:
                best = (i, a, (x, y, x + bw, y + bh))
        if best is None:
            return None
        i, a, box = best
        mask = (labels == i).astype(np.uint8) * 255
        t_appear = float(np.median(self.since[labels == i]))
        return ObjectCandidate(tuple(float(v) for v in box), mask, a / total, t_appear)

    def _near_person(self, box, person_mask: np.ndarray) -> bool:
        pad = self.cfg.isolation_ratio * float(np.hypot(self.h, self.w))
        x1, y1, x2, y2 = G.to_int(G.clip(G.expand(box, pad, pad), self.w, self.h))
        return bool(person_mask[y1:y2, x1:x2].any())


@dataclass
class ObjectObservation:
    status: str             # present | absent | occluded | uncertain
    present_ratio: float
    visible_ratio: float


class ObjectMonitor:
    def __init__(self, cand: ObjectCandidate, cfg: ObjectCfg):
        self.cfg = cfg
        self.mask = cand.mask_small > 0
        self.box_small = cand.box_small
        self.n = int(self.mask.sum())

    def set_mask(self, mask: np.ndarray, box_small) -> None:
        """물체 영역 보정 결과로 교체."""
        self.mask = mask.astype(bool)
        self.box_small = box_small
        self.n = int(self.mask.sum())

    def observe(self, fg_mask: np.ndarray, person_mask: np.ndarray) -> ObjectObservation:
        visible = self.mask & ~(person_mask > 0)
        nv = int(visible.sum())
        vis_ratio = nv / max(1, self.n)
        if vis_ratio < self.cfg.min_visible_ratio:
            return ObjectObservation("occluded", float("nan"), vis_ratio)
        pr = float((fg_mask[visible] > 0).mean()) if nv else 0.0
        if pr >= self.cfg.present_ratio:
            st = "present"
        elif pr <= self.cfg.absent_ratio:
            st = "absent"
        else:
            st = "uncertain"
        return ObjectObservation(st, pr, vis_ratio)


def person_mask_small(shape_hw, boxes_full: List[Box], scale: float, margin_px: float) -> np.ndarray:
    """원본 좌표 사람 bbox → 작업 해상도 마스크 (margin만큼 확장)."""
    boxes = [G.expand(G.scale(b, scale), margin_px, margin_px) for b in boxes_full]
    return G.boxes_mask(shape_hw, boxes)
