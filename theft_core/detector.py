"""S1 — 사람 검출·추적.

백엔드
- ultralytics : YOLO11n(.pt / TensorRT .engine) + ByteTrack. Jetson GPU에서 실행.
- cache       : Jetson에서 미리 기록한 추적 결과(json)를 재생. 노트북(GPU 없음)에서 S0/S2/S3 로직을
                빠르게 개발·실험할 때 사용. 비용(시간) 수치는 반드시 Jetson 실측을 쓴다.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import DetectorCfg
from .types import Detection


class PersonTracker(ABC):
    name = "base"

    @abstractmethod
    def start_clip(self, clip_id: str) -> None:
        """클립이 바뀔 때 추적 상태 초기화."""

    @abstractmethod
    def track(self, image: np.ndarray, frame_idx: int) -> List[Detection]:
        ...

    def end_clip(self) -> None:
        pass


class UltralyticsTracker(PersonTracker):
    name = "ultralytics"

    def __init__(self, cfg: DetectorCfg):
        from ultralytics import YOLO  # 지연 import: cache 모드에서는 ultralytics 불필요

        self.cfg = cfg
        self.model = YOLO(cfg.model, task="detect")
        self._first = True

    def start_clip(self, clip_id: str) -> None:
        self._first = True  # persist=False 로 한 번 호출 → 트래커 새로 생성

    def track(self, image: np.ndarray, frame_idx: int) -> List[Detection]:
        kw = dict(persist=not self._first, classes=[0], conf=self.cfg.conf, iou=self.cfg.iou,
                  imgsz=self.cfg.imgsz, tracker=self.cfg.tracker, verbose=False)
        if self.cfg.device is not None:
            kw["device"] = self.cfg.device
        if self.cfg.half and not str(self.cfg.model).endswith(".engine"):
            kw["half"] = True
        res = self.model.track(image, **kw)[0]
        self._first = False
        out: List[Detection] = []
        boxes = res.boxes
        if boxes is None or boxes.id is None:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for b, i, c in zip(xyxy, ids, confs):
            out.append(Detection(int(i), (float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(c)))
        return out

    def warmup(self, h: int = 720, w: int = 1280) -> None:
        dummy = np.zeros((h, w, 3), np.uint8)
        self.start_clip("warmup")
        for _ in range(3):
            self.track(dummy, 0)


class CachedTracker(PersonTracker):
    name = "cache"

    def __init__(self, cfg: DetectorCfg):
        self.dir = Path(cfg.cache_dir)
        self._frames: Dict[int, List[Detection]] = {}

    def start_clip(self, clip_id: str) -> None:
        path = self.dir / f"{clip_id}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"track cache not found: {path}\n"
                f"  → Jetson에서 먼저 `cache-tracks`를 실행하고 결과를 가져오세요 (docs/SETUP.md 참고).")
        data = json.loads(path.read_text(encoding="utf-8"))
        self._frames = {
            int(k): [Detection(int(d[0]), (d[1], d[2], d[3], d[4]), d[5]) for d in v]
            for k, v in data["frames"].items()
        }

    def track(self, image: np.ndarray, frame_idx: int) -> List[Detection]:
        return list(self._frames.get(frame_idx, []))


class RecordingTracker(PersonTracker):
    """다른 트래커를 감싸 결과를 cache json으로 저장."""

    def __init__(self, inner: PersonTracker, cache_dir: str):
        self.inner = inner
        self.name = f"record({inner.name})"
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._clip: Optional[str] = None
        self._frames: Dict[int, list] = {}

    def start_clip(self, clip_id: str) -> None:
        self._clip, self._frames = clip_id, {}
        self.inner.start_clip(clip_id)

    def track(self, image: np.ndarray, frame_idx: int) -> List[Detection]:
        dets = self.inner.track(image, frame_idx)
        self._frames[frame_idx] = [[d.track_id, *[round(v, 1) for v in d.box], round(d.conf, 3)] for d in dets]
        return dets

    def end_clip(self) -> None:
        if self._clip is None:
            return
        path = self.dir / f"{self._clip}.json"
        path.write_text(json.dumps({"clip_id": self._clip, "frames": self._frames}), encoding="utf-8")
        self.inner.end_clip()


def build_tracker(cfg: DetectorCfg) -> PersonTracker:
    if cfg.backend == "ultralytics":
        return UltralyticsTracker(cfg)
    if cfg.backend == "cache":
        return CachedTracker(cfg)
    raise ValueError(f"unknown detector backend: {cfg.backend}")
