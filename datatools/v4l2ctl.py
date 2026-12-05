"""v4l2-ctl 없이 V4L2 카메라 제어값을 읽고 쓰기 (Linux ioctl 직접 호출, 추가 설치 불필요).

공지 11쪽의 cam_setup.sh(v4l2-ctl -c ...)와 같은 일을 한다. 대여 보드에 v4l-utils가 없고 sudo/인터넷이 없어서 만들었다.
OpenCV의 set()과 달리 포맷·프레임레이트를 건드리지 않으므로, 녹화(ffmpeg)가 스트리밍 중일 때도 값을 넣을 수 있다.

    python -m datatools.v4l2ctl /dev/video0                         # 현재 값 보기
    python -m datatools.v4l2ctl /dev/video0 gain=64 exposure_time_absolute=333
"""
from __future__ import annotations

import ctypes
import fcntl
import os
import sys
from typing import Dict, Optional

# <linux/videodev2.h>
_BASE = 0x00980900          # V4L2_CID_BASE (user class)
_CAMERA = 0x009A0900        # V4L2_CID_CAMERA_CLASS_BASE
CONTROLS: Dict[str, int] = {
    "white_balance_automatic": _BASE + 12,      # 구 이름 white_balance_temperature_auto
    "gain": _BASE + 19,
    "white_balance_temperature": _BASE + 26,
    "auto_exposure": _CAMERA + 1,               # 1 = Manual, 3 = Aperture priority (구 이름 exposure_auto)
    "exposure_time_absolute": _CAMERA + 2,      # 100µs 단위 (구 이름 exposure_absolute)
    "exposure_dynamic_framerate": _CAMERA + 3,  # 0 = fps 자동 저하 끔 (구 이름 exposure_auto_priority)
}
ALIASES = {"white_balance_temperature_auto": "white_balance_automatic", "exposure_auto": "auto_exposure",
           "exposure_absolute": "exposure_time_absolute", "exposure_auto_priority": "exposure_dynamic_framerate"}


class _Control(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


def _iowr(nr: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr   # _IOWR('V', nr, size)


VIDIOC_G_CTRL = _iowr(27, ctypes.sizeof(_Control))
VIDIOC_S_CTRL = _iowr(28, ctypes.sizeof(_Control))


class V4L2Device:
    def __init__(self, device: str = "/dev/video0"):
        self.fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)

    def close(self) -> None:
        os.close(self.fd)

    def __enter__(self) -> "V4L2Device":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def _cid(name: str) -> int:
        name = ALIASES.get(name, name)
        if name not in CONTROLS:
            raise KeyError(f"unknown control {name} (지원: {', '.join(CONTROLS)})")
        return CONTROLS[name]

    def get(self, name: str) -> Optional[int]:
        c = _Control(self._cid(name), 0)
        try:
            fcntl.ioctl(self.fd, VIDIOC_G_CTRL, c)
            return int(c.value)
        except OSError:
            return None

    def set(self, name: str, value: int) -> bool:
        c = _Control(self._cid(name), int(value))
        try:
            fcntl.ioctl(self.fd, VIDIOC_S_CTRL, c)
            return True
        except OSError:
            return False

    def dump(self) -> Dict[str, Optional[int]]:
        return {k: self.get(k) for k in CONTROLS}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    dev = argv[0] if argv else "/dev/video0"
    with V4L2Device(dev) as d:
        for kv in argv[1:]:
            k, v = kv.split("=", 1)
            print(f"set {k}={v}: {'ok' if d.set(k, int(v)) else 'FAILED'}")
        for k, v in d.dump().items():
            print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
