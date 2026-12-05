"""반출 시각 추정 규칙 비교 — Jetson 실행 결과(taken 이벤트의 근거 기록)만으로, 재실행 없이.

    python report/take_time_rules.py outputs/plan2_vlm/reg35d

가림 구간 = 물체 존재 판단(presence)의 '마지막으로 보인 시각' ~ '사라진 것이 보인 시각'.
몸으로 가려 들린 순간이 영상에 없을 때 어느 시점으로 추정할지가 규칙의 차이다.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rules(ev):
    ls, ab, raw, fsm = ev.get("presence_last_seen"), ev.get("presence_absent"), ev.get("presence_raw"), \
        ev.get("t_take_fsm", ev["t_take"])
    if ls is None or ab is None:
        return {k: ev["t_take"] for k in ("A", "B", "C", "D", "E", "F")}
    gap = ab - ls
    occluded = raw is not None and raw - ls > 1.0          # 현재 코드가 '가림 규칙'을 쓰는 조건
    return {
        "A": ls + 0.5 if occluded else raw,                    # 현재: 가림 시작 + 0.5초
        "B": ls + gap / 2 if occluded else raw,                # 가림 구간의 가운데
        "C": ls + min(gap / 2, 1.0) if occluded else raw,      # 가운데, 단 시작 후 최대 1초
        "D": fsm,                                              # 보정 안 함 (FSM 전경 기반 가운데)
        "E": ls + min(gap / 2, 1.5) if occluded else raw,      # 가운데, 단 시작 후 최대 1.5초
        # 혼합: 존재 판단이 'FSM이 본 마지막 시각보다 1초 넘게 앞서 이미 사라짐'이라 하면 FSM이 속은 것(가방·그림자)
        #       → 존재 판단(A), 아니면 FSM 가운데(D). 존재 판단은 물건을 끌어당기면 일찍 '사라짐'으로 속는다
        "F": (ls + 0.5 if occluded else raw) if (ev.get("last_present") or 0) - ls > 1.0 else fsm,
    }


def main(run_dir: str) -> None:
    lab = {r["clip_id"]: r for r in csv.DictReader(open(ROOT / "clips" / "labels.csv", encoding="utf-8"))}
    names = {"A": "현재(시작+0.5)", "B": "가운데", "C": "가운데·최대1.0", "D": "보정 안 함", "E": "가운데·최대1.5",
             "F": "혼합(어긋날 때만)"}
    hit = {k: 0 for k in names}; err = {k: [] for k in names}; n = 0
    print("clip  정답   " + "  ".join(f"{k}" .rjust(6) for k in names) + "   가림(초)")
    for f in sorted(Path(run_dir, "clips").glob("*.json")):
        cid = f.stem[:4]
        if lab.get(cid, {}).get("answer") != "THEFT":
            continue
        r = json.loads(f.read_text(encoding="utf-8"))["P"]
        tks = [e for e in r["events"] if e["kind"] == "taken" and not e.get("same_track")]
        if not tks:
            continue
        ev = tks[-1]; gt = float(lab[cid]["t_take"]); est = rules(ev); n += 1
        cells = []
        for k in names:
            e = est[k] - gt; err[k].append(abs(e)); ok = abs(e) <= 1.0; hit[k] += ok
            cells.append(f"{e:+5.2f}{' ' if ok else '✘'}")
        g = (ev.get("presence_absent") or 0) - (ev.get("presence_last_seen") or 0)
        print(f"{cid}  {gt:5.1f}  " + " ".join(cells) + f"   {g:4.1f}")
    print()
    for k, nm in names.items():
        print(f"  {k} {nm:14s} ±1초 안 {hit[k]}/{n}   평균 오차 {sum(err[k]) / max(1, n):.2f}s   최대 {max(err[k]):.2f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "outputs" / "plan2_vlm" / "reg35d"))
