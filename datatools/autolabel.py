"""자동 라벨링 — 녹화된 클립에서 labels.csv를 사람 손 없이 만든다.

  clip_id · type : 파일명(c001_T1_on.mp4)에서
  answer         : 유형에서 (T* → THEFT, N* → OWNER)
  diff           : 유형 기본값 (녹화 때 바꾼 값이 있으면 유지)
  t_take         : 영상 분석 (T*, N1만. N2~N5는 '-')
      1) 기존 파이프라인(S0~S2)으로 물체 위치(ROI)와 놓인 시각을 찾는다
      2) ROI 픽셀을 물체/빈 책상/가림 3종으로 분류한 존재도 시계열을 클립 전체에 대해 계산한다 (사후 분석이라 앞뒤를 모두 봄)
      3) 클립 전체에서 물체가 제자리에 '보인' 마지막 프레임 = 들리는 순간 = t_take

확인이 필요한 클립만 플래그(flags)를 달고, 모든 클립에 확인용 이미지(review/<clip>.jpg)를 만든다.

    python -m datatools.autolabel clips/ --out clips/labels.csv            (Jetson: YOLO 엔진 사용)
    python -m datatools.autolabel clips/ --set detector.backend=cache      (노트북: 추적 캐시 재생)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from theft_core import geometry as G
from theft_core.config import Config
from theft_core.detector import PersonTracker
from theft_core.pipeline import TheftPipeline
from theft_core.presence import ObjectPresence, PresenceSample, estimate_take
from theft_core.video import VideoSource

from .labels import DEFAULT_DIFF, answer_of, needs_take_time, parse_name, read_labels, write_labels

ROOT = Path(__file__).resolve().parents[1]
GAP_WARN_SEC = 1.0          # 마지막으로 보인 뒤 '없음'이 확인되기까지 이보다 길면 확인 필요
PIPE_DISAGREE_SEC = 1.5     # 실시간 파이프라인 추정과 이보다 차이 나면 확인 필요
MIN_BG_FRAMES = 5           # 빈 책상 기준으로 쓸 최소 프레임 수


class _DetectionLog(PersonTracker):
    """파이프라인의 트래커를 감싸 프레임별 사람 bbox를 기록 (빈 책상 프레임 고르기용)."""

    def __init__(self, inner: PersonTracker):
        self.inner, self.name = inner, inner.name
        self.boxes: Dict[int, List] = {}

    def start_clip(self, clip_id: str) -> None:
        self.boxes = {}
        self.inner.start_clip(clip_id)

    def track(self, image, frame_idx: int):
        dets = self.inner.track(image, frame_idx)
        self.boxes[frame_idx] = [d.box for d in dets]
        return dets

    def end_clip(self) -> None:
        self.inner.end_clip()

    def boxes_at(self, n_frames: int) -> List[List]:
        """검출을 건너뛴 프레임은 직전 검출을 그대로 쓴다 (파이프라인과 동일)."""
        out, last = [], []
        for i in range(n_frames):
            last = self.boxes.get(i, last)
            out.append(last)
        return out


def _empty_desk_frames(crops, times, boxes, roi, t_before: float, pad: float) -> List:
    """물체가 나타나기 전, ROI에 사람이 겹치지 않은 프레임 = 빈 책상 기준.
    (사람은 아무 때나 나타나므로 '시작 N초'를 빈 화면으로 가정하지 않는다)"""
    area = G.expand(roi, pad, pad)
    return [c for c, t, bx in zip(crops, times, boxes)
            if t < t_before and not any(G.intersect(b, area) > 0 for b in bx)]


def analyze_clip(path: Path, clip_type: str, pipe: TheftPipeline, cfg: Config) -> Tuple[Dict, List]:
    """→ (결과 dict, 존재도 시계열[(t, present, coverage)])"""
    log = _DetectionLog(pipe.tracker)
    pipe.tracker = log
    try:
        res = pipe.run_clip(path)["B1"]
    finally:
        pipe.tracker = log.inner
    # 기준 물체 = 마지막 '주인 아닌 사람의 반출'로 이어진 물체 (없으면 마지막으로 놓인 물체).
    # 첫 번째 placed는 사람이 지나가며 생긴 가짜 변화일 수 있다 (실측 c016·c020: 바닥·빈 책상 자리)
    takes = [e for e in res.events if e["kind"] == "taken"]
    placed_all = [e for e in res.events if e["kind"] == "placed"]
    real = [e for e in takes if not e.get("same_track")]
    anchor_t = real[-1]["t"] if real else float("inf")
    placed = next((e for e in reversed(placed_all) if e["t"] <= anchor_t), placed_all[-1] if placed_all else None)
    if real:
        takes = real
    out: Dict = {"flags": [], "t_take": None, "t_absent": None, "gap": None,
                 "pipe_t_take": takes[-1]["t_take"] if takes else None, "roi": None}
    if placed is None:
        out["flags"].append("물체 미검출")
        return out, []
    roi = placed["roi"]
    out["roi"] = roi

    # 존재도 기준: 빈 책상 = 물체 등장 전 + ROI에 사람 없음, 물체 = 놓임 확정 직후 1초 (주변에 사람 없음이 보장됨)
    t_placed = placed["t"]
    with VideoSource(str(path)) as src:
        pres = ObjectPresence(roi, src.width, src.height)
        crops, times = [], []
        for fr in src:
            crops.append(pres.crop(fr.image))
            times.append(fr.t)
    pad = 0.5 * max(roi[2] - roi[0], roi[3] - roi[1])
    bg = _empty_desk_frames(crops, times, log.boxes_at(len(crops)), roi, placed["t_appear"] - 0.3, pad)
    if len(bg) < MIN_BG_FRAMES:
        out["flags"].append("빈 책상 프레임 부족(처음부터 사람이 물건 자리에 있었음)")
        return out, []
    obj = [c for c, t in zip(crops, times) if t_placed <= t <= t_placed + 1.0]
    # ROI는 물체 bbox를 roi_pad 만큼 넓힌 것 → 역산해 물체 자체 bbox(core)를 구한다
    p = cfg.object.roi_pad
    cx, cy = (roi[0] + roi[2]) / 2, (roi[1] + roi[3]) / 2
    hw, hh = (roi[2] - roi[0]) / (2 * (1 + 2 * p)), (roi[3] - roi[1]) / (2 * (1 + 2 * p))
    core = (cx - hw, cy - hh, cx + hw, cy + hh)
    if not bg or not obj or pres.fit(bg, obj, core) < 30:
        out["flags"].append("물체 영역 판별 불가(색이 책상과 비슷)")
        return out, []

    samples: List[PresenceSample] = [pres.measure_crop(c) for c in crops]
    est = estimate_take(times, samples)
    out.update({"t_take": est.t_take, "t_absent": est.t_absent, "gap": est.gap, "final_absent": est.final_absent})

    if needs_take_time(clip_type):
        if not est.final_absent:
            out["flags"].append("반출 미검출(유형상 있어야 함)")
        elif est.gap is not None and est.gap > GAP_WARN_SEC:
            out["flags"].append(f"가림 구간 {est.gap:.1f}s — 시각 확인")
        if est.final_absent and out["pipe_t_take"] is not None and abs(out["pipe_t_take"] - est.t_take) > PIPE_DISAGREE_SEC:
            out["flags"].append("실시간 추정과 차이 큼")
    elif est.final_absent:
        out["flags"].append("물건이 끝까지 사라짐(유형과 불일치)")
    series = [(t, s.present, s.coverage) for t, s in zip(times, samples)]
    return out, series


# ---------------------------------------------------------------------- review image
def review_sheet(path: Path, info: Dict, series: List, out_path: Path, title: str) -> None:
    """반출 시각 전후 프레임(ROI 주변 확대) + 존재도 그래프."""
    tiles = []
    t0 = info.get("t_take")
    roi = info.get("roi")
    with VideoSource(str(path)) as src:
        W, H, fps = src.width, src.height, src.fps
        if roi is not None:
            cx, cy = (roi[0] + roi[2]) / 2, (roi[1] + roi[3]) / 2
            half = max(roi[2] - roi[0], roi[3] - roi[1]) * 2.0 + 60
            box = (int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half)))
        else:
            box = (0, 0, W, H)
        offsets = [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0] if t0 is not None else []
        for off in offsets:
            t = max(0.0, t0 + off)
            src.cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, fr = src.cap.read()
            if not ok:
                continue
            if roi is not None:
                cv2.rectangle(fr, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (0, 0, 255), 2)
            im = cv2.resize(fr[box[1]:box[3], box[0]:box[2]], (220, 220))
            cv2.putText(im, f"{t:.1f}s ({off:+.1f})", (4, 18), 0, 0.5, (0, 0, 255) if off == 0 else (255, 255, 255), 2)
            tiles.append(im)
    width = 220 * 7
    if tiles:
        strip = np.hstack(tiles + [np.zeros((220, 220, 3), np.uint8)] * (7 - len(tiles)))
    else:
        strip = np.zeros((220, width, 3), np.uint8)
    plot = np.full((140, width, 3), 255, np.uint8)
    if series:
        T = series[-1][0] or 1.0
        for (t, p, c) in series:
            x = int(t / T * (width - 1))
            if c > 0:
                cv2.line(plot, (x, 130), (x, 130 - int(c * 50)), (200, 200, 200), 1)
            if p == p:
                cv2.circle(plot, (x, 130 - int(p * 110)), 1, (0, 120, 0), -1)
        if t0 is not None:
            x = int(t0 / T * (width - 1))
            cv2.line(plot, (x, 0), (x, 139), (0, 0, 255), 1)
        cv2.putText(plot, "presence (green) / coverage (gray)", (6, 14), 0, 0.45, (0, 0, 0), 1)
    head = np.full((34, width, 3), 255, np.uint8)
    cv2.putText(head, title, (6, 24), 0, 0.6, (0, 0, 0), 2)
    ok, buf = cv2.imencode(".jpg", np.vstack([head, strip, plot]))
    if ok:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(buf.tobytes())


# ---------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", help="클립 폴더 또는 파일")
    ap.add_argument("--out", help="labels.csv 경로 (기본: 첫 클립 폴더/labels.csv)")
    ap.add_argument("--config", default=str(ROOT / "plan1_reid" / "config.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL")
    ap.add_argument("--types", default="", help="파일명 규칙이 아닌 클립의 유형 지정, 예: 도난=T2,주인회수=N1")
    ap.add_argument("--only-new", action="store_true", help="labels.csv에 t_take가 이미 있는 클립은 건너뜀")
    args = ap.parse_args(argv)

    paths: List[Path] = []
    for s in args.clips:
        p = Path(s)
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() == ".mp4") if p.is_dir() else [p]
    if not paths:
        sys.exit("no clips")
    out_csv = Path(args.out) if args.out else paths[0].parent / "labels.csv"
    overrides = dict(kv.split("=", 1) for kv in args.types.split(",") if "=" in kv)

    cfg = Config.load(Path(args.config), args.set)
    cfg.output.save_crops = False
    pipe = TheftPipeline(cfg, None, ["B1"])
    labels = read_labels(out_csv)
    report_rows = []
    for path in paths:
        meta = parse_name(path.stem)
        if meta is None and path.stem in overrides:
            meta = {"clip_id": path.stem, "type": overrides[path.stem], "tag": "-"}
        if meta is None:
            print(f"[skip] {path.name}: 파일명이 cNNN_<유형>_<태그> 형식이 아님 (--types 로 지정 가능)")
            continue
        cid, ctype = meta["clip_id"], meta["type"]
        old = labels.get(cid, {})
        if args.only_new and old.get("t_take") not in (None, ""):
            continue
        info, series = analyze_clip(path, ctype, pipe, cfg)
        t_take = info["t_take"] if needs_take_time(ctype) and info.get("final_absent") else None
        labels[cid] = {"clip_id": cid, "type": ctype, "answer": answer_of(ctype),
                       "t_take": f"{t_take:.1f}" if t_take is not None else "-",
                       "diff": old.get("diff") or (DEFAULT_DIFF.get(ctype[:2], "-") if ctype.startswith("T") else "-")}
        flag_txt = "; ".join(info["flags"]) or "OK"
        title = f"{path.name}  type={ctype}  t_take={labels[cid]['t_take']}  [{flag_txt}]"
        review_sheet(path, info, series, out_csv.parent / "review" / f"{path.stem}.jpg", title)
        if series:  # 존재도 시계열 (디버그·보고서용)
            with open(out_csv.parent / "review" / f"{path.stem}_presence.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "present", "coverage"])
                w.writerows([(round(t, 3), round(p, 3) if p == p else "", round(c, 3)) for t, p, c in series])
        report_rows.append({"clip": path.name, "type": ctype, "t_take": labels[cid]["t_take"],
                            "gap": None if info["gap"] is None else round(info["gap"], 2),
                            "pipe_t_take": None if info["pipe_t_take"] is None else round(info["pipe_t_take"], 2),
                            "flags": flag_txt})
        print(f"{path.name:28s} {ctype:4s} t_take={labels[cid]['t_take']:>5s}  {flag_txt}", flush=True)

    write_labels(out_csv, labels)
    rep = out_csv.parent / "autolabel_report.csv"
    with open(rep, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "type", "t_take", "gap", "pipe_t_take", "flags"])
        w.writeheader()
        w.writerows(report_rows)
    need = [r for r in report_rows if r["flags"] != "OK"]
    print(f"\n→ {out_csv}  ({len(report_rows)} clips, 확인 필요 {len(need)}개 — {out_csv.parent / 'review'} 의 이미지 참고)")


if __name__ == "__main__":
    main()
