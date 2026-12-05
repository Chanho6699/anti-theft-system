"""S0 — 변화 감지 (매 프레임, CPU, 저해상도).

- 기준 화면: 시작 `bg_init_sec` 초 프레임의 픽셀별 중앙값. 사람은 언제든 나타날 수 있으므로
  픽셀마다 '사람이 처음 닿기 전' 프레임만 쓴다 (사람이 닿은 뒤 = 물건이 놓였을 수 있음).
  시작부터 사람에 가려져 있던 픽셀은 '미확인'으로 두고, 이후 사람 없이 `bg_learn_sec` 동안
  정지해 있으면 그 값으로 채운다 → 시작에 사람이 서 있어도 떠난 자리가 물체로 오인되지 않음.
- fg_mask : 기준 화면 대비 달라진 픽셀 (= '새로 생긴 것': 물체 + 사람 + 그림자)
            밝기 차이 OR 색(Lab a,b) 차이. 색 기준은 흰 책상 위 연보라 필통처럼 밝기가 비슷한 물체용이며,
            그림자는 색이 그대로라 이 기준으로 잡히지 않는다. 화면 전체의 밝기·색 이동(자동 노출·WB)은
            직전 프레임 배경 픽셀의 중앙값으로 보정한다
- absorb()  : 물체가 아닌 것으로 판정된 정지 변화(사람 없이 생긴 변화)를 기준 화면에 흡수
- motion  : 직전 프레임 대비 움직인 픽셀 비율 → S1(YOLO)을 깨우는 게이트 신호
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .config import ChangeCfg, VideoCfg


@dataclass
class ChangeResult:
    gray: np.ndarray       # 작업 해상도, 밝기 보정 후
    small_bgr: np.ndarray  # 작업 해상도 컬러
    fg_mask: np.ndarray    # uint8 0/255, 기준 화면 대비 변화
    motion_ratio: float    # 직전 프레임 대비 움직인 픽셀 비율
    fg_ratio: float        # 전체 대비 전경 비율
    gain: float


class ChangeDetector:
    def __init__(self, cfg: ChangeCfg, vcfg: VideoCfg, frame_w: int, frame_h: int, fps: float):
        self.cfg = cfg
        self.scale = vcfg.work_width / float(frame_w)        # 원본 → 작업 해상도
        self.work_size = (vcfg.work_width, int(round(frame_h * self.scale)))
        self.init_frames = max(1, int(round(vcfg.bg_init_sec * fps)))
        self._init_buf: List[np.ndarray] = []
        self._init_cover: List[np.ndarray] = []
        self.known: Optional[np.ndarray] = None               # 기준 화면이 확인된 픽셀
        self._still_n: Optional[np.ndarray] = None            # 미확인 픽셀: 사람 없이 정지한 연속 프레임 수
        self.learn_frames = max(1, int(round(vcfg.bg_learn_sec * fps)))
        self.unknown_ratio = 0.0
        self.bg_bgr: Optional[np.ndarray] = None
        self.bg_gray: Optional[np.ndarray] = None
        self._bg_chroma: Optional[np.ndarray] = None
        self._bg_lab: Optional[np.ndarray] = None             # uint8 Lab — 색 차이 기준용
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_fg: Optional[np.ndarray] = None
        self._gain = 1.0
        k = max(1, cfg.morph_ksize)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    @property
    def ready(self) -> bool:
        return self.bg_gray is not None

    # ------------------------------------------------------------------
    def _prep(self, frame_bgr: np.ndarray):
        small = cv2.resize(frame_bgr, self.work_size, interpolation=cv2.INTER_LINEAR)  # 직후 blur로 aliasing 완화
        k = self.cfg.blur_ksize | 1
        small = cv2.GaussianBlur(small, (k, k), 0)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small, gray

    @staticmethod
    def _chroma(bgr: np.ndarray) -> np.ndarray:
        f = bgr.astype(np.float32)
        return f / (f.sum(axis=2, keepdims=True) + 1.0)

    def feed(self, frame_bgr: np.ndarray, person_mask: Optional[np.ndarray] = None) -> Optional[ChangeResult]:
        """person_mask: 작업 해상도 사람 마스크 (직전 검출 기준). 없으면 사람이 없다고 본다."""
        small, gray = self._prep(frame_bgr)
        if not self.ready:
            self._init_buf.append(small)
            cover = np.zeros(gray.shape, bool) if person_mask is None else person_mask > 0
            self._init_cover.append(cover)
            if len(self._init_buf) >= self.init_frames:
                self._build_background()
            return None
        return self._compare(small, gray, person_mask)

    def _build_background(self) -> None:
        stack = np.stack(self._init_buf, axis=0)                      # N,H,W,3
        touched = np.logical_or.accumulate(np.stack(self._init_cover, axis=0), axis=0)
        n_valid = (~touched).sum(axis=0)
        med = np.median(stack, axis=0)
        partial = (n_valid < len(stack)) & (n_valid > 0)
        if partial.any():                                             # 사람이 닿기 전 프레임만으로 중앙값
            ys, xs = np.nonzero(partial)
            sub = stack[:, ys, xs].astype(np.float32)                 # N,K,3
            sub[touched[:, ys, xs]] = np.nan
            med[ys, xs] = np.nanmedian(sub, axis=0)
        self.known = n_valid > 0
        med[~self.known] = 0
        self.bg_bgr = med.astype(np.uint8)
        self.bg_gray = cv2.cvtColor(self.bg_bgr, cv2.COLOR_BGR2GRAY)
        self._bg_chroma = self._chroma(self.bg_bgr)
        self._bg_lab = cv2.cvtColor(self.bg_bgr, cv2.COLOR_BGR2LAB)
        self._still_n = np.zeros(self.known.shape, np.uint16)
        self.unknown_ratio = float((~self.known).mean())
        self._init_buf.clear()
        self._init_cover.clear()

    def absorb(self, mask: np.ndarray) -> None:
        """지정 영역(작업 해상도 마스크)을 현재 모습으로 기준 화면에 흡수 — 물체가 아닌 것으로 판정된 정지 변화용."""
        m = mask > 0
        if not m.any() or getattr(self, "_last_small", None) is None:
            return
        m = cv2.dilate(m.astype(np.uint8), self._kernel, iterations=2) > 0   # 경계의 번짐까지
        self.bg_gray[m] = self._last_gray[m]
        self.bg_bgr[m] = self._last_small[m]
        self._bg_chroma[m] = self._chroma(self._last_small[m][None])[0]
        self._bg_lab[m] = cv2.cvtColor(self._last_small, cv2.COLOR_BGR2LAB)[m]

    def _learn_unknown(self, small: np.ndarray, gray: np.ndarray, person_mask: Optional[np.ndarray]) -> None:
        """미확인 픽셀: 사람 없이 learn_frames 동안 정지해 있으면 현재 값을 기준 화면으로 채택."""
        unk = ~self.known
        ok = unk.copy()
        if person_mask is not None:
            ok &= person_mask == 0
        if self._prev_gray is not None:
            ok &= cv2.absdiff(gray, self._prev_gray) < self.cfg.motion_thresh
        self._still_n[ok] += 1
        self._still_n[unk & ~ok] = 0
        done = unk & (self._still_n >= self.learn_frames)
        if done.any():
            self.bg_gray[done] = gray[done]
            self.bg_bgr[done] = small[done]
            self._bg_chroma[done] = self._chroma(small[done][None])[0]
            self._bg_lab[done] = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[done]
            self.known |= done
            self.unknown_ratio = float((~self.known).mean())

    def _estimate_gain(self, gray: np.ndarray) -> float:
        """전역 밝기 보정 계수. 직전 프레임에서 '배경'이었던 픽셀만으로 bg/현재 밝기 비의 중앙값을 구한다.
        (프레임 전체 중앙값을 쓰면 어두운 옷의 사람이 화면을 크게 가릴 때 보정이 폭주한다)"""
        valid = None if self.known.all() else self.known
        if self._prev_fg is not None:
            valid = cv2.dilate(self._prev_fg, self._kernel, iterations=3) == 0
            if not self.known.all():
                valid &= self.known
            if cv2.countNonZero(valid.view(np.uint8)) < 0.2 * valid.size:          # 배경이 거의 안 보이면 직전 값 유지
                return self._gain
        # 2픽셀 간격 표본으로 충분 (중앙값 추정)
        sub = (slice(None, None, 2), slice(None, None, 2))
        g, b = gray[sub], self.bg_gray[sub]
        if valid is not None:
            v = valid[sub]
            g, b = g[v], b[v]
        else:
            g, b = g.ravel(), b.ravel()
        bright = b > 20                     # 너무 어두운 배경 픽셀은 비율이 불안정
        if bright.sum() < 100:
            return self._gain
        ratio = (b[bright].astype(np.float32) + 1.0) / (g[bright].astype(np.float32) + 1.0)
        self._gain = float(np.clip(np.median(ratio), 0.7, 1.4))
        return self._gain

    def _chroma_change(self, small: np.ndarray) -> np.ndarray:
        """밝기는 비슷하지만 색이 다른 픽셀. 화이트밸런스가 자동으로 바뀌는 카메라에서는 화면 전체의 색이 같이
        움직이므로, 직전 프레임에서 배경이었던 픽셀의 a,b 이동량 중앙값을 빼고 비교한다 (밝기 gain 보정과 같은 방식).
        속도: 8비트 OpenCV 연산 + L1 거리(|Δa|+|Δb|) — 실측 2.6ms → 0.5ms 수준."""
        L, a, b = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2LAB))
        bL, ba, bb = cv2.split(self._bg_lab)
        sub = (slice(None, None, 4), slice(None, None, 4))
        ref = self.known[sub] if self._prev_fg is None else (self._prev_fg[sub] == 0) & self.known[sub]
        if ref.sum() > 100:
            sa = int(np.median(a[sub][ref].astype(np.int16) - ba[sub][ref]))
            sb = int(np.median(b[sub][ref].astype(np.int16) - bb[sub][ref]))
            if sa:
                ba = np.clip(ba.astype(np.int16) + sa, 0, 255).astype(np.uint8)
            if sb:
                bb = np.clip(bb.astype(np.int16) + sb, 0, 255).astype(np.uint8)
        d = cv2.add(cv2.absdiff(a, ba), cv2.absdiff(b, bb))          # L1 (포화 덧셈)
        bright = cv2.max(L, bL) >= self.cfg.chroma_min_l
        return (d > int(round(self.cfg.chroma_thresh * 1.25))) & bright

    def _compare(self, small: np.ndarray, gray: np.ndarray, person_mask: Optional[np.ndarray]) -> ChangeResult:
        cfg = self.cfg
        gain = 1.0
        if cfg.gain_compensation:
            gain = self._estimate_gain(gray)
            if abs(gain - 1.0) > 0.01:
                gray = cv2.convertScaleAbs(gray, alpha=gain)

        if self.unknown_ratio > 0:
            self._learn_unknown(small, gray, person_mask)

        diff = cv2.absdiff(gray, self.bg_gray)
        fg = (diff > cfg.diff_thresh)
        if cfg.chroma_thresh > 0:
            fg |= self._chroma_change(small)
        if self.unknown_ratio > 0:
            fg &= self.known                  # 기준을 모르는 픽셀은 '변화'로 보지 않음

        if cfg.shadow_suppress and fg.any():
            # 그림자 = 배경보다 적당히 어두워졌지만 색 비율(chromaticity)은 그대로인 픽셀. 후보 픽셀만 계산
            ys, xs = np.nonzero(fg)
            g = gray[ys, xs].astype(np.float32)
            ratio = (g + 1.0) / (self.bg_gray[ys, xs].astype(np.float32) + 1.0)
            px = small[ys, xs].astype(np.float32)
            chroma = px / (px.sum(axis=1, keepdims=True) + 1.0)
            chroma_d = np.abs(chroma - self._bg_chroma[ys, xs]).sum(axis=1)
            shadow = (ratio > cfg.shadow_ratio_lo) & (ratio < cfg.shadow_ratio_hi) & (chroma_d < cfg.shadow_chroma_thresh)
            fg[ys[shadow], xs[shadow]] = False

        fg_mask = fg.astype(np.uint8) * 255
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)
        self._prev_fg = fg_mask
        self._last_small, self._last_gray = small, gray

        if self._prev_gray is None:
            motion_ratio = 1.0  # 첫 비교 프레임은 S1을 한 번 깨운다
        else:
            _, mv = cv2.threshold(cv2.absdiff(gray, self._prev_gray), cfg.motion_thresh, 1, cv2.THRESH_BINARY)
            motion_ratio = cv2.countNonZero(mv) / float(mv.size)
        self._prev_gray = gray

        return ChangeResult(gray=gray, small_bgr=small, fg_mask=fg_mask, motion_ratio=motion_ratio,
                            fg_ratio=cv2.countNonZero(fg_mask) / float(fg_mask.size), gain=gain)
