"""사람 track 기록과 옷차림 crop 저장소.

- TrackHistory: track_id별 (t, box) 이력 → "누가 언제 ROI 근처에 있었나" 질의
- CropBank    : track_id별 옷차림 crop. 시간 간격을 유지하며 솎아내 주인의 정면/뒷모습을 함께 보존
"""
from __future__ import annotations

import dataclasses

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import geometry as G
from .config import CropCfg
from .types import Box, Detection, PersonCrop


@dataclass
class TrackSample:
    t: float
    box: Box


class TrackHistory:
    def __init__(self, max_samples: int = 3000):
        self._h: Dict[int, Deque[TrackSample]] = defaultdict(lambda: deque(maxlen=max_samples))

    def update(self, t: float, dets: List[Detection]) -> None:
        for d in dets:
            self._h[d.track_id].append(TrackSample(t, d.box))

    def last_seen(self, tid: int) -> Optional[TrackSample]:
        q = self._h.get(tid)
        return q[-1] if q else None

    def max_gap(self, tid: int, t0: float, t1: float) -> float:
        """[t0, t1] 동안 이 track이 연속으로 안 보인 가장 긴 시간 (구간 끝까지 포함). 기록이 없으면 inf."""
        ts = [s.t for s in self._h.get(tid, ()) if t0 <= s.t <= t1]
        if not ts:
            return float("inf")
        gaps = [b - a for a, b in zip(ts, ts[1:])] + [ts[0] - t0, t1 - ts[-1]]
        return max(gaps)

    def first_seen(self, tid: int) -> Optional[TrackSample]:
        q = self._h.get(tid)
        return q[0] if q else None

    def ids(self) -> List[int]:
        return list(self._h.keys())

    def nearest_to(self, roi: Box, t0: float, t1: float, max_dist: float = float("inf")) -> Optional[int]:
        """[t0, t1] 구간에서 ROI에 가장 가까이 접근한 track. 거리 같으면 더 많이 겹친 쪽."""
        best: Optional[Tuple[float, float, int]] = None
        for tid, q in self._h.items():
            for s in q:
                if s.t < t0 or s.t > t1:
                    continue
                d = G.edge_distance(s.box, roi)
                if d > max_dist:
                    continue
                key = (d, -G.intersect(s.box, roi), tid)
                if best is None or key < best:
                    best = key
        return best[2] if best else None

    def distance_now(self, tid: int, roi: Box) -> Optional[float]:
        s = self.last_seen(tid)
        return None if s is None else G.edge_distance(s.box, roi)


class CropBank:
    def __init__(self, cfg: CropCfg, frame_w: int, frame_h: int):
        self.cfg = cfg
        self.fw, self.fh = frame_w, frame_h
        self._crops: Dict[int, List[PersonCrop]] = defaultdict(list)
        self._run_count = 0

    def maybe_add(self, frame_idx: int, t: float, image: np.ndarray, dets: List[Detection],
                  fg_mask_small: Optional[np.ndarray], small_scale: float) -> None:
        """S1이 실행된 프레임에서 호출. every_n_runs 마다 각 track의 crop 저장."""
        self._run_count += 1
        if (self._run_count - 1) % max(1, self.cfg.every_n_runs):
            return
        for d in dets:
            crop = self._make_crop(frame_idx, t, image, d, fg_mask_small, small_scale)
            if crop is None:
                continue
            bank = self._crops[d.track_id]
            bank.append(crop)
            if len(bank) > self.cfg.max_per_track:
                # 가장 처음/마지막은 유지하고 짝수 인덱스만 남겨 시간 분포 보존
                kept = bank[::2]
                if kept[-1] is not bank[-1]:
                    kept.append(bank[-1])
                self._crops[d.track_id] = kept

    def _make_crop(self, frame_idx: int, t: float, image: np.ndarray, d: Detection,
                   fg_small: Optional[np.ndarray], s: float) -> Optional[PersonCrop]:
        cfg = self.cfg
        x1, y1, x2, y2 = G.to_int(G.clip(d.box, self.fw, self.fh))
        bw, bh = x2 - x1, y2 - y1
        if bh < cfg.min_height_ratio * self.fh or bw < 8:
            return None
        m = cfg.edge_margin_px
        t_top, t_bot = y1 <= m, y2 >= self.fh - m
        t_side = x1 <= m or x2 >= self.fw - m

        out_h = cfg.out_height
        out_w = max(8, int(round(bw * out_h / bh)))
        img = cv2.resize(image[y1:y2, x1:x2], (out_w, out_h), interpolation=cv2.INTER_AREA)

        mask = None
        if fg_small is not None:
            sx1, sy1, sx2, sy2 = G.to_int(G.scale((x1, y1, x2, y2), s))
            sub = fg_small[sy1:max(sy2, sy1 + 1), sx1:max(sx2, sx1 + 1)]
            if sub.size:
                mask = cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_NEAREST)

        # 품질: 화면 대비 크기 × 잘림 패널티 × 신뢰도
        q = (bh / self.fh) * (0.6 if t_side else 1.0) * (0.85 if t_bot else 1.0) * d.conf
        sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        return PersonCrop(d.track_id, t, frame_idx, img, mask, (x1, y1, x2, y2), t_top, t_bot, t_side, q, sharp)

    def get(self, tid: Optional[int], t0: float = -1e9, t1: float = 1e9) -> List[PersonCrop]:
        if tid is None:
            return []
        return [c for c in self._crops.get(tid, []) if t0 <= c.t <= t1]

    def latest(self, tid: int) -> Optional[PersonCrop]:
        bank = self._crops.get(tid)
        return bank[-1] if bank else None

    def all_tracks(self) -> Dict[int, List[PersonCrop]]:
        return self._crops


def usable_crops(crops: List[PersonCrop], blur_ratio: float = 0.5, size_ratio: float = 0.7,
                 min_keep: int = 2) -> List[PersonCrop]:
    """판정에 쓸 crop만 남긴다 — 화면에 들어오거나 나가는 순간의 crop은 옆이 잘리고(몸 일부만), 작고, 흔들려 있다.
    - 옆이 잘린 crop 제외 (위·아래 잘림은 구도 탓이라 허용: 보이는 부분끼리 비교)
    - 같은 track의 bbox 높이 중앙값 × size_ratio 보다 작은 crop 제외 (반쯤 들어온 상태)
    - 같은 track의 선명도 중앙값 × blur_ratio 보다 흐린 crop 제외 (빠르게 움직이는 중)
    걸러서 min_keep장 미만이면 품질 순으로 채운다 (판정 자체를 포기하지 않도록)."""
    if len(crops) <= min_keep:
        return list(crops)
    heights = np.array([c.box[3] - c.box[1] for c in crops], np.float32)
    sharp = np.array([c.sharpness for c in crops], np.float32)
    h_ref, s_ref = float(np.median(heights)), float(np.median(sharp))
    keep = [c for c, h, s in zip(crops, heights, sharp)
            if not c.truncated_side and h >= size_ratio * h_ref and s >= blur_ratio * s_ref]
    if len(keep) < min_keep:
        rest = sorted((c for c in crops if c not in keep), key=lambda c: c.quality, reverse=True)
        keep += rest[:min_keep - len(keep)]
    return sorted(keep, key=lambda c: c.t)


def enhance_dark_pair(owner: List[PersonCrop], taker: List[PersonCrop], trigger: int = 60,
                      target: float = 0.45) -> Tuple[List[PersonCrop], List[PersonCrop], float]:
    """저조도 대책 (저조도 ReID 연구의 '판정 전 밝기 보정'): 두 쪽 crop의 몸 밝기가 낮으면 같은 감마 곡선을 양쪽에 적용.
    양쪽에 '같은' 곡선을 쓰므로 밝기 순서(검정 < 갈색)는 유지된다 — crop마다 따로 맞추면 옷 밝기 차이가 지워진다.
    → (owner, taker, gamma). gamma == 1.0 이면 보정 안 함."""
    vals = []
    for c in owner + taker:
        v = cv2.cvtColor(c.image, cv2.COLOR_BGR2HSV)[..., 2]
        h = v.shape[0]
        body = v[int(h * 0.15):]
        if c.mask is not None and (c.mask[int(h * 0.15):] > 0).mean() > 0.2:
            body = body[c.mask[int(h * 0.15):] > 0]
        vals.append(float(np.median(body)))
    if not vals:
        return owner, taker, 1.0
    level = float(np.median(vals))
    if level >= trigger:
        return owner, taker, 1.0
    gamma = float(np.clip(np.log(target) / np.log(max(level, 2.0) / 255.0), 0.3, 1.0))
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    fix = lambda cs: [dataclasses.replace(c, image=cv2.LUT(c.image, lut)) for c in cs]
    return fix(owner), fix(taker), gamma


def select_diverse(crops: List[PersonCrop], k: int) -> List[PersonCrop]:
    """품질 상위 + 시간 분산: 시간순으로 k구간 나눠 각 구간 최고 품질 1장씩."""
    if len(crops) <= k:
        return list(crops)
    crops = sorted(crops, key=lambda c: c.t)
    chunks = np.array_split(np.arange(len(crops)), k)
    return [max((crops[i] for i in ch), key=lambda c: c.quality) for ch in chunks if len(ch)]


def body_region(crop: PersonCrop, head_ratio: float) -> Tuple[int, int]:
    """판정에 쓸 세로 범위 [y0, y1). 상단이 화면 안이면 머리(위 head_ratio)를 제외 — 얼굴 사용 금지 규칙."""
    h = crop.image.shape[0]
    y0 = 0 if crop.truncated_top else int(round(h * head_ratio))
    return y0, h


def mask_head(crop: PersonCrop, head_ratio: float) -> np.ndarray:
    """머리 영역을 회색으로 칠한 이미지 (상위 판정 모델 입력용)."""
    img = crop.image.copy()
    y0, _ = body_region(crop, head_ratio)
    if y0 > 0:
        img[:y0] = 127
    return img
