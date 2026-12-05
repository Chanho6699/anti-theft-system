"""제출 데이터셋 규격 검사 — 우리 데이터는 다른 팀의 test 세트가 되므로 형식 오류가 없어야 한다 (공지 15쪽).

    python -m datatools.validate clips/
검사: 파일명(cNNN_<유형>_<태그>.mp4) · labels.csv 형식/값 · 영상-라벨 1:1 대응 · 1280x720 · 30fps · 길이(≤40초 권장)
      · 프레임 누락 · t_take 필요 유형(T*, N1)의 값 · THEFT/OWNER 개수(각 10 이상) · 유형별 분포
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2

from .labels import FIELDS, TYPES, answer_of, needs_take_time, parse_name, read_labels


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--min-each", type=int, default=10, help="THEFT/OWNER 각각 최소 개수")
    args = ap.parse_args(argv)
    folder = Path(args.folder)
    errors, warns = [], []

    labels_path = folder / "labels.csv"
    labels = read_labels(labels_path)
    if not labels:
        errors.append("labels.csv 없음 또는 비어 있음")
    else:
        header = labels_path.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
        if header != FIELDS:
            errors.append(f"labels.csv 헤더가 {FIELDS} 가 아님: {header}")

    videos = {}
    for p in sorted(folder.glob("*.mp4")):
        meta = parse_name(p.stem)
        if meta is None:
            errors.append(f"파일명 규칙 위반: {p.name} (예: c001_T1_on.mp4)")
            continue
        videos[meta["clip_id"]] = (p, meta)
        cap = cv2.VideoCapture(str(p))
        w, h, fps, n = cap.get(3), cap.get(4), cap.get(5), int(cap.get(7))
        cap.release()
        if (int(w), int(h)) != (1280, 720):
            errors.append(f"{p.name}: 해상도 {int(w)}x{int(h)} (1280x720 필요)")
        if abs(fps - 30) > 0.5:
            errors.append(f"{p.name}: fps {fps:.2f} (30 필요)")
        dur = n / fps if fps else 0
        if dur > 40.5:
            warns.append(f"{p.name}: 길이 {dur:.1f}s (공지: 최대 40초)")
        if n < 0.97 * round(dur) * 30 or dur < 15:
            warns.append(f"{p.name}: 프레임 {n}개 / 길이 {dur:.1f}s — 누락 또는 너무 짧음")

    for cid, (p, meta) in videos.items():
        row = labels.get(cid)
        if row is None:
            errors.append(f"{p.name}: labels.csv에 {cid} 없음")
            continue
        if row["type"] != meta["type"]:
            errors.append(f"{cid}: 파일명 유형 {meta['type']} ≠ 라벨 유형 {row['type']}")
        if row["answer"] != answer_of(row["type"]):
            errors.append(f"{cid}: answer {row['answer']} 가 유형 {row['type']}와 불일치")
        t = row["t_take"].strip()
        if needs_take_time(row["type"]):
            if t in ("", "-"):
                errors.append(f"{cid} ({row['type']}): t_take 비어 있음 → autolabel 실행 또는 확인 필요")
            else:
                try:
                    float(t)
                except ValueError:
                    errors.append(f"{cid}: t_take 값 오류 {t!r}")
        elif t not in ("-",):
            warns.append(f"{cid} ({row['type']}): 공지 예시상 t_take는 '-' (현재 {t!r})")
    for cid in labels:
        if cid not in videos:
            errors.append(f"labels.csv의 {cid}에 해당하는 영상 없음")

    ans = Counter(r["answer"] for r in labels.values())
    types = Counter(r["type"][:2] for r in labels.values())
    for a in ("THEFT", "OWNER"):
        if ans[a] < args.min_each:
            warns.append(f"{a} {ans[a]}개 (제출 기준 {args.min_each}개)")
    print(f"클립 {len(videos)}개 · THEFT {ans['THEFT']} · OWNER {ans['OWNER']}")
    print("유형별: " + "  ".join(f"{t}={types.get(t, 0)}" for t in TYPES))
    for w in warns:
        print(f"[경고] {w}")
    for e in errors:
        print(f"[오류] {e}")
    print("규격 검사 통과" if not errors else f"오류 {len(errors)}개 — 수정 필요")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
