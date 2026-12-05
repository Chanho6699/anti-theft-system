"""S0 → S1 게이트: 언제 YOLO를 돌릴지 결정 (Cascade의 첫 게이트).

움직임이 없고 화면에 사람도 없으면 YOLO를 건너뛴다. 대신 heartbeat 간격으로는 반드시 1회 돌려
정지한 사람을 놓치지 않는다. 건너뛴 프레임에서는 직전 검출 결과를 그대로 사용한다.
"""
from __future__ import annotations

from .config import GateCfg


class DetectorGate:
    def __init__(self, cfg: GateCfg):
        self.cfg = cfg
        self.last_run = -10**9
        self.runs = 0
        self.skips = 0

    def should_run(self, frame_idx: int, motion_ratio: float, people_visible: bool) -> bool:
        if not self.cfg.enabled:
            run = True
        else:
            since = frame_idx - self.last_run
            if since >= self.cfg.heartbeat_frames:
                run = True
            elif people_visible:
                run = since >= self.cfg.active_stride
            else:
                run = motion_ratio >= self.cfg.motion_wake_ratio
        if run:
            self.last_run = frame_idx
            self.runs += 1
        else:
            self.skips += 1
        return run
