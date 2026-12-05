"""디버그 영상/라이브 데모 오버레이: FSM 상태 · 최근 이벤트(시각) · 판정 경로 · fps."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import geometry as G
from .types import FsmState, JudgePath, Verdict

STATE_COLOR = {
    FsmState.INIT: (160, 160, 160), FsmState.EMPTY: (200, 200, 200), FsmState.PLACED: (80, 200, 80),
    FsmState.OWNER_AWAY: (0, 200, 255), FsmState.TAKEN: (0, 0, 255),
}
VERDICT_COLOR = {Verdict.THEFT: (0, 0, 255), Verdict.OWNER: (60, 200, 60), Verdict.UNKNOWN: (0, 200, 255)}
PATH_TEXT = {
    JudgePath.FAST: "FAST (light only)", JudgePath.ESCALATE: "ESCALATE (heavy)", JudgePath.FORCED: "LIGHT-FORCED",
    JudgePath.TRACK: "SAME TRACK", JudgePath.NO_OWNER: "NO OWNER", JudgePath.NO_EVENT: "-",
}


def _event_en(ev) -> Optional[tuple]:
    """화면용 짧은 영문 이벤트 (cv2 글꼴은 한글 불가). 잦은 가림/해제는 생략."""
    k = ev["kind"]
    tid = lambda v: "?" if v is None else f"id{v}"
    if k == "monitor_start":
        return "monitoring started", (200, 200, 200)
    if k == "person_enter":
        return f"person {tid(ev.get('track'))} entered", (255, 200, 0)
    if k == "person_exit":
        return f"person {tid(ev.get('track'))} left", (180, 180, 180)
    if k == "placed":
        return f"object placed -> owner {tid(ev.get('owner_id'))}", (80, 220, 80)
    if k == "owner_away":
        return "owner away", (0, 200, 255)
    if k == "absent_start":
        return f"object missing (confirm in {ev.get('debounce', 0):.1f}s)", (255, 0, 255)
    if k == "absent_cancel":
        return "object seen again -> cancel", (180, 180, 180)
    if k == "taken":
        return f"TAKEN by {tid(ev.get('taker_id'))}, take ~{ev.get('t_take', 0):.1f}s", (0, 0, 255)
    if k == "returned":
        return "object returned -> cancel", (80, 220, 80)
    if k == "judged":
        o = next(iter(ev.get("outcomes", {}).values()), {})
        v = o.get("verdict", "?")
        return f"judged: {v}", VERDICT_COLOR.get(Verdict(v), (255, 255, 255)) if v in ("THEFT", "OWNER", "UNKNOWN")             else (255, 255, 255)
    if k == "judge_error":
        return "judge error", (0, 0, 255)
    return None


def _event_log(img, events, n: int = 5) -> None:
    rows = [(ev["t"], *r) for ev in events for r in [_event_en(ev)] if r is not None][-n:]
    if not rows:
        return
    w = img.shape[1]
    x = w - 470
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 10, 10), (w - 8, 22 + 28 * len(rows)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, dst=img)
    for i, (t, s_, color) in enumerate(rows):
        _text(img, f"{t:5.1f}s  {s_}", (x, 34 + 28 * i), color, 0.55)


def _text(img, s, org, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw(frame: np.ndarray, info, fps: Optional[float] = None) -> np.ndarray:
    img = frame.copy()
    for d in info.dets:
        x1, y1, x2, y2 = G.to_int(d.box)
        color = (255, 128, 0)
        if info.owner_id is not None and d.track_id == info.owner_id:
            color = (80, 200, 80)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        _text(img, f"id{d.track_id}{' OWNER' if d.track_id == info.owner_id else ''}", (x1 + 4, max(20, y1 + 22)), color, 0.6)
    if info.roi is not None:
        x1, y1, x2, y2 = G.to_int(info.roi)
        cv2.rectangle(img, (x1, y1), (x2, y2), STATE_COLOR.get(info.state, (255, 255, 255)), 2)
        if info.obj_status:
            _text(img, info.obj_status, (x1, max(18, y1 - 6)), (255, 255, 255), 0.55)

    _text(img, f"t={info.t:5.1f}s  state={info.state.value}", (12, 36), STATE_COLOR.get(info.state, (255, 255, 255)), 1.0)
    line2 = f"S1 {'RUN' if info.detector_ran else 'skip'}  motion={info.motion:.3f}"
    if fps is not None:
        line2 += f"  {fps:4.1f} fps"
    _text(img, line2, (12, 72), (220, 220, 220), 0.75)
    _event_log(img, getattr(info, "events", None) or [])
    _verdict_banner(img, info)
    return img


def _verdict_banner(img: np.ndarray, info) -> None:
    """하단 판정 배너 — 공지(가산점) 요구: 판정 경로를 '바로 결론 / 상위 판정 / 보류'로 보이게."""
    h, w = img.shape[:2]
    if info.judging:
        lines = [("JUDGING ...  owner vs taker (S3 running in background)", (0, 200, 255), 0.9),
                 (f"take at {info.t_take:.1f}s  |  light -> heavy (VLM) if ambiguous" if info.t_take is not None
                  else "light -> heavy (VLM) if ambiguous", (230, 230, 230), 0.6)]
    elif info.outcome is not None:
        o = info.outcome
        if o.path == JudgePath.FAST:
            route = "FAST: light only (decided at once)"
        elif o.path == JudgePath.ESCALATE:
            route = "ESCALATE: light ambiguous -> heavy (VLM)"
        else:
            route = PATH_TEXT.get(o.path, o.path.value)
        verdict = o.verdict.value + ("  (HOLD)" if o.verdict == Verdict.UNKNOWN else "")
        tt = f"  t_take {info.t_take:.1f}s" if info.t_take is not None and o.verdict == Verdict.THEFT else ""
        detail = ""
        if o.light is not None and o.light.distance == o.light.distance:
            detail = f"light d={o.light.distance:.2f}"
            if o.heavy is not None:
                detail += f"  |  heavy {o.heavy.verdict.value} ({o.heavy.latency_ms / 1000:.1f}s)"
        lines = [(f"[{o.policy}] {verdict}{tt}", VERDICT_COLOR.get(o.verdict, (255, 255, 255)), 1.0),
                 (route + (f"   {detail}" if detail else ""), (230, 230, 230), 0.6)]
    else:
        return
    box_h = 26 + 34 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - box_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    y = h - box_h + 34
    for s_, color, scale in lines:
        _text(img, s_, (14, y), color, scale)
        y += 34
