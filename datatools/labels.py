"""클립 파일명 규칙과 labels.csv 입출력 (공지 15쪽 형식)."""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional

FIELDS = ["clip_id", "type", "answer", "t_take", "diff"]
NAME_RE = re.compile(r"^(c\d{3})_([TN]\d[a-z]?)_([A-Za-z0-9]+)$")   # c001_T1_on

# 유형 → 주인과 반출자의 차이 (공지 14쪽). 녹화 시 바꿀 수 있다.
DEFAULT_DIFF = {"T1": "color", "T2": "logo", "T3": "type", "T4": "item", "T5": "color"}
TYPES = ["T1", "T2", "T3", "T4", "T5", "N1", "N2", "N3", "N4", "N5"]


def parse_name(stem: str) -> Optional[Dict[str, str]]:
    m = NAME_RE.match(stem)
    if not m:
        return None
    return {"clip_id": m.group(1), "type": m.group(2), "tag": m.group(3)}


def answer_of(clip_type: str) -> str:
    return "THEFT" if clip_type.upper().startswith("T") else "OWNER"


def needs_take_time(clip_type: str) -> bool:
    """t_take가 있어야 하는 유형: 도난(T*) 전부 + 주인이 가져가는 N1. N2~N5는 '-' (공지 예시)."""
    t = clip_type.upper()
    return t.startswith("T") or t.startswith("N1")


def read_labels(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["clip_id"]: r for r in csv.DictReader(f)}


def write_labels(path: Path, rows: Dict[str, Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for cid in sorted(rows):
            w.writerow(rows[cid])


def next_clip_id(existing: List[str]) -> str:
    nums = [int(c[1:]) for c in existing if re.fullmatch(r"c\d{3}", c)]
    return f"c{(max(nums) + 1 if nums else 1):03d}"
