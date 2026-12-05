"""평가 — labels.csv 대비 점수, 유형별 결과, 비용 요약.

채점 규칙 (공지 18쪽)
- THEFT 클립: THEFT + |t_pred - t_take| ≤ t_tol 일 때만 정답 (시각이 벗어나면 wrong_time)
- OWNER 클립: 답만 맞으면 정답
- UNKNOWN: 부분 점수 / OWNER 클립에 THEFT: 오경보 / THEFT 클립에 OWNER: 놓침(더 큰 감점)
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import ScoreCfg


@dataclass
class Label:
    clip_id: str
    type: str
    answer: str
    t_take: Optional[float]
    diff: str

    @property
    def base_type(self) -> str:
        m = re.match(r"^([TN]\d+)", self.type)
        return m.group(1) if m else self.type


def _parse_t(s: str) -> Optional[float]:
    s = (s or "").strip()
    return None if s in ("", "-") else float(s)


def load_labels(path: Path) -> Dict[str, Label]:
    out: Dict[str, Label] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["clip_id"].strip()
            out[cid] = Label(cid, row.get("type", "").strip(), row["answer"].strip().upper(),
                             _parse_t(row.get("t_take", "-")), row.get("diff", "-").strip())
    return out


def score_clip(pred: str, t_pred: Optional[float], label: Label, s: ScoreCfg) -> (str, float, Optional[float]):
    """→ (outcome, score, |dt|)"""
    dt = None
    if label.t_take is not None and t_pred is not None:
        dt = abs(t_pred - label.t_take)
    if pred == "UNKNOWN":
        return "unknown", s.unknown, dt
    if label.answer == "THEFT":
        if pred == "OWNER":
            return "miss", s.miss, dt
        if dt is not None and dt <= s.t_tol:
            return "correct", s.correct, dt
        return "wrong_time", s.wrong_time, dt
    # OWNER 클립
    if pred == "THEFT":
        return "false_alarm", s.false_alarm, dt
    return "correct", s.correct, dt


def evaluate(rows: Iterable[Dict[str, Any]], labels: Dict[str, Label], s: ScoreCfg) -> Dict[str, Any]:
    """rows: ClipResult.to_row() 형식(하나의 policy). 라벨 없는 클립은 건너뜀."""
    per_clip: List[Dict[str, Any]] = []
    for r in rows:
        lab = labels.get(r["clip_id"])
        if lab is None:
            continue
        t_pred = None if r["t_take"] in ("-", None) else float(r["t_take"])
        outcome, sc, dt = score_clip(r["pred"], t_pred, lab, s)
        per_clip.append({**r, "type": lab.base_type, "answer": lab.answer, "gt_t_take": lab.t_take,
                         "outcome": outcome, "score": sc, "abs_dt": None if dt is None else round(dt, 3)})

    def summarize(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        cnt = defaultdict(int)
        for it in items:
            cnt[it["outcome"]] += 1
        theft = [it for it in items if it["answer"] == "THEFT"]
        dts = [it["abs_dt"] for it in theft if it["abs_dt"] is not None and it["pred"] == "THEFT"]
        return {
            "n": n, "score": round(sum(it["score"] for it in items), 3),
            "score_mean": round(sum(it["score"] for it in items) / n, 3),
            "accuracy": round(cnt["correct"] / n, 3),
            "correct": cnt["correct"], "unknown": cnt["unknown"], "false_alarm": cnt["false_alarm"],
            "miss": cnt["miss"], "wrong_time": cnt["wrong_time"],
            "theft_recall": round(sum(it["outcome"] == "correct" for it in theft) / len(theft), 3) if theft else None,
            "mean_abs_dt": round(sum(dts) / len(dts), 3) if dts else None,
            "heavy_calls": sum(int(it.get("heavy_calls", 0)) for it in items),
            "yolo_runs": sum(int(it.get("yolo_runs", 0)) for it in items),
            "mean_ms_per_clip": round(sum(float(it.get("total_ms", 0)) for it in items) / n, 1),
        }

    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in per_clip:
        by_type[it["type"]].append(it)
    return {"overall": summarize(per_clip),
            "per_type": {k: summarize(v) for k, v in sorted(by_type.items())},
            "clips": per_clip}


# ---------------------------------------------------------------------- report
def markdown_report(results_by_policy: Dict[str, Dict[str, Any]], title: str = "Evaluation") -> str:
    lines = [f"# {title}", "", "## 실험군 비교", "",
             "| policy | n | score | acc | THEFT recall | unknown | false alarm | miss | wrong time | mean |Δt| | heavy calls | YOLO runs | ms/clip |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, ev in results_by_policy.items():
        o = ev["overall"]
        if not o.get("n"):
            continue
        lines.append(f"| {p} | {o['n']} | {o['score']} | {o['accuracy']} | {o['theft_recall']} | {o['unknown']} | "
                     f"{o['false_alarm']} | {o['miss']} | {o['wrong_time']} | {o['mean_abs_dt']} | {o['heavy_calls']} | "
                     f"{o['yolo_runs']} | {o['mean_ms_per_clip']} |")
    lines += ["", "## 유형별 정확도", ""]
    types = sorted({t for ev in results_by_policy.values() for t in ev["per_type"]})
    lines.append("| policy | " + " | ".join(types) + " |")
    lines.append("|---|" + "---|" * len(types))
    for p, ev in results_by_policy.items():
        cells = []
        for t in types:
            s = ev["per_type"].get(t, {})
            cells.append(f"{s.get('correct', 0)}/{s.get('n', 0)}" if s.get("n") else "-")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    lines += ["", "## 클립별", "", "| clip | type | answer | policy | pred | t_pred | t_gt | outcome | path |",
              "|---|---|---|---|---|---|---|---|---|"]
    for p, ev in results_by_policy.items():
        for c in ev["clips"]:
            lines.append(f"| {c['clip_id']} | {c['type']} | {c['answer']} | {p} | {c['pred']} | {c['t_take']} | "
                         f"{c['gt_t_take'] if c['gt_t_take'] is not None else '-'} | {c['outcome']} | {c['path']} |")
    return "\n".join(lines) + "\n"
