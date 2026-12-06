"""프레임 입력 — 녹화 클립(오프라인)과 웹캠(라이브)을 같은 인터페이스로 제공."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np


@dataclass
class Frame:
    index: int
    t: float            # 초. 파일: index / fps (재현 가능), 카메라: 시작 후 경과 시간
    image: np.ndarray   # BGR 원본 해상도


def clip_id_from_path(path: Union[str, Path]) -> str:
    """`c001_T1_on.mp4` → `c001`. 규칙에 안 맞으면 파일명(stem) 전체."""
    stem = Path(path).stem
    return stem.split("_", 1)[0] if "_" in stem else stem


class VideoSource:
    def __init__(self, source: Union[str, int, Path], max_seconds: float = 0.0,
                 width: int = 1280, height: int = 720, fps: int = 30):
        self.is_camera = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        self.max_seconds = max_seconds
        if self.is_camera:
            self.cap = self._open_camera(int(source), width, height, fps)
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(path)
            # 한글 경로 호환: OpenCV(FFmpeg)는 UTF-8 경로를 받는다
            self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source: {source}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or float(fps)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_camera else -1
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @staticmethod
    def _open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") else cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 720p30은 보통 MJPG만 지원
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        # 버퍼 1은 일부 웹캠(Innomaker U20CAM)에서 15fps로 떨어짐 (실측: 1 → 15.1fps, 2 → 30.2fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap

    def __iter__(self) -> Iterator[Frame]:
        if self.is_camera:
            yield from self._frames()
            return
        # 파일: 디코딩을 별도 스레드에서 미리 해 둔다 (디코딩과 S0~S3 처리를 겹쳐 실행 → 대기 시간 숨김)
        q: "queue.Queue" = queue.Queue(maxsize=8)
        stop = threading.Event()

        def put(item) -> bool:
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def worker():
            try:
                for fr in self._frames():
                    if not put(fr):
                        return
            finally:
                put(None)            # 소비자가 먼저 멈췄으면(stop) 넣지 않고 끝냄

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            while True:
                fr = q.get()
                if fr is None:
                    break
                yield fr
        finally:
            stop.set()
            th.join(timeout=2)

    def _frames(self) -> Iterator[Frame]:
        idx = 0
        t0: Optional[float] = None
        while True:
            ok, img = self.cap.read()
            if not ok:
                break
            if self.is_camera:
                now = time.monotonic()
                t0 = now if t0 is None else t0
                t = now - t0
            else:
                t = idx / self.fps
            if self.max_seconds > 0 and t > self.max_seconds:
                break
            yield Frame(idx, t, img)
            idx += 1

    def release(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
