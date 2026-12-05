"""보고서용 실패 사례 그림 생성 (노트북에서 실행, clips/ 의 영상 사용).

    python report/make_figures.py

- 물건 주변만 잘라 시간순으로 나열한다 (얼굴이 화면에 들어오지 않게 — 공지: 얼굴 사용 금지·초상권)
- 빨간 상자 = 시스템이 감시한 물체 영역(ROI)
출력: report/figures/*.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
Box = Tuple[int, int, int, int]


def _frame(cap: cv2.VideoCapture, t: float) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
    ok, f = cap.read()
    return f if ok else None


def strip(clip: str, times: Sequence[float], view: Box, roi: Optional[Box], name: str,
          notes: Optional[Sequence[str]] = None, tile_w: int = 320, cols: int = 4) -> Path:
    """view = 잘라낼 영역(원본 좌표), roi = 표시할 감시 영역."""
    cap = cv2.VideoCapture(str(ROOT / "clips" / f"{clip}.mp4"))
    x1, y1, x2, y2 = view
    tile_h = int(round(tile_w * (y2 - y1) / (x2 - x1)))
    tiles: List[np.ndarray] = []
    for i, t in enumerate(times):
        f = _frame(cap, t)
        if f is None:
            continue
        if roi is not None:
            cv2.rectangle(f, roi[:2], roi[2:], (0, 0, 255), 2)
        tile = cv2.resize(f[y1:y2, x1:x2], (tile_w, tile_h))
        label = f"{t:.1f}s" + (f"  {notes[i]}" if notes and i < len(notes) and notes[i] else "")
        cv2.rectangle(tile, (0, 0), (tile_w, 24), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    img = np.vstack(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jpg"
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])  # 한글 경로 대응
    path.write_bytes(buf.tobytes())
    return path


def main() -> None:
    figs = [
        # 1. 가림 중 반출 시각 지연 (c009 T4): 가방·몸이 물건 자리를 가린 동안 '있음'으로 착각
        strip("c009_T4_on", [28.0, 29.0, 29.7, 30.5, 31.5, 32.5, 33.0, 34.0], (300, 250, 900, 700), None,
              "fail1_c009_occlusion", ["", "", "grab", "lifted", "", "", "FSM 33.0", ""]),
        # 2. 옮겨서 되돌려 놓기 (c002 N2)
        strip("c002_N2_on", [8.0, 18.5, 19.5, 21.5, 23.0, 39.0], (380, 330, 980, 700), None,
              "fail2_c002_moved_back", ["placed", "lifted", "", "put back", "shifted", ""], cols=3),
        # 3. 사람 없이 생긴 변화를 물체로 등록 (c028 N1: 창문 밝기 변화)
        strip("c028_N1_on", [1.0, 4.0, 5.0, 6.5], (0, 150, 1280, 720), (294, 321, 546, 483),
              "fail3_c028_lighting", ["", "", "window light", "registered"]),
        # 4. 가짜 물체가 감시 자리를 차지 (c020 N2: 빈 책상 자리 → 실제 물건은 왼쪽 빨간 캔)
        strip("c020_N2_on", [4.0, 7.0, 9.5, 22.0, 24.5, 27.0], (0, 200, 1280, 720), (676, 377, 724, 419),
              "fail4_c020_phantom", ["", "owner places can", "", "other picks", "puts back", ""], cols=3),
        # 5. 저조도: 어두운 옷이 거의 검정 (c008 T5: 검정 → 자주)
        strip("c008_T5_on", [9.0, 30.5, 31.5, 33.0], (500, 0, 1280, 720), None,
              "fail5_c008_dark", ["owner (black)", "taker (maroon)", "", "drink gone"]),
        # 6. 남은 한계: 같은 사람이 다른 방향에서 회수 (c027 N1)
        strip("c027_N1_on", [7.0, 10.0, 25.5, 27.5], (0, 0, 1280, 720), None,
              "fail6_c027_view", ["owner places", "", "owner returns", "takes"]),
        # 7. 남은 한계: 몸으로 2초 넘게 가린 T5 (c015)
        strip("c015_T5_on", [29.8, 30.0, 30.6, 31.2, 31.8, 32.4], (330, 250, 730, 520), None,
              "fail7_c015_long_occlusion", ["", "last seen", "", "", "", "gone"], cols=3),
    ]
    for p in figs:
        print("→", p.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
