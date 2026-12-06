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


def _event_log(img, events, n: int = 5, top: int = 0) -> None:
    rows = [(ev["t"], *r) for ev in events for r in [_event_en(ev)] if r is not None][-n:]
    if not rows:
        return
    w = img.shape[1]
    x = w - 470
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 10, top + 10), (w - 8, top + 22 + 28 * len(rows)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, dst=img)
    for i, (t, s_, color) in enumerate(rows):
        _text(img, f"{t:5.1f}s  {s_}", (x, top + 34 + 28 * i), color, 0.55)


def _text(img, s, org, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


# 큰 판정 배너 색 (BGR) — 시연 공지: 도난은 빨강, 그 밖(주인·정상)은 초록, 보류는 노랑
BANNER_COLOR = {"red": (40, 40, 215), "green": (60, 160, 50), "yellow": (0, 200, 255), "gray": (110, 110, 110)}
STATE_NOTE = {
    FsmState.EMPTY: "watching - no object", FsmState.PLACED: "object registered",
    FsmState.OWNER_AWAY: "owner away - guarding object", FsmState.TAKEN: "object missing - checking",
}


def banner_spec(info, countdown: Optional[float] = None) -> dict:
    """화면 상단 큰 판정 표시 내용. 브라우저 화면(--web)도 같은 값을 쓴다.
    key: STARTING / NORMAL / JUDGING / THEFT / OWNER / HOLD, color: red·green·yellow·gray"""
    if countdown is not None:
        return {"key": "STARTING", "label": f"STARTING {int(countdown) + 1}", "sub": "please clear the scene",
                "color": "gray"}
    if info is None or info.state == FsmState.INIT:
        return {"key": "STARTING", "label": "STARTING", "sub": "learning the empty scene - keep it clear",
                "color": "gray"}
    if info.judging:
        return {"key": "JUDGING", "label": "JUDGING...", "sub": "object taken - comparing owner and taker",
                "color": "gray"}
    o = info.outcome
    # 도난·보류는 다시 시작할 때까지 유지. 주인 판정 뒤 물건이 새로 놓이면 다시 '감시 중'으로 표시
    if o is not None and not (o.verdict == Verdict.OWNER and info.state in (FsmState.PLACED, FsmState.OWNER_AWAY)):
        tt = f"taken at {info.t_take:.1f}s" if info.t_take is not None else ""
        if o.verdict == Verdict.THEFT:
            return {"key": "THEFT", "label": "THEFT", "sub": f"another person took it  {tt}".rstrip(), "color": "red"}
        if o.verdict == Verdict.OWNER:
            why = "same person (tracked)" if o.path == JudgePath.TRACK else "owner took it back"
            return {"key": "OWNER", "label": "OWNER", "sub": why, "color": "green"}
        return {"key": "HOLD", "label": "HOLD", "color": "yellow",
                "sub": "owner not seen" if o.path == JudgePath.NO_OWNER else "cannot tell owner from taker"}
    return {"key": "NORMAL", "label": "NORMAL", "sub": STATE_NOTE.get(info.state, ""), "color": "green"}


def _big_banner(img: np.ndarray, spec: dict) -> int:
    """상단 띠 + 큰 글씨. 띠 높이를 돌려준다."""
    h, w = img.shape[:2]
    bh = max(80, int(h * 0.17))
    cv2.rectangle(img, (0, 0), (w, bh), BANNER_COLOR[spec["color"]], -1)
    fg = (20, 20, 20) if spec["color"] == "yellow" else (255, 255, 255)
    font, scale = cv2.FONT_HERSHEY_DUPLEX, bh / 38.0
    thick = max(2, int(scale * 2.2))
    (tw, th), _ = cv2.getTextSize(spec["label"], font, scale, thick)
    y = (bh + th) // 2
    cv2.putText(img, spec["label"], (int(w * 0.025), y), font, scale, fg, thick, cv2.LINE_AA)
    if spec.get("sub"):
        cv2.putText(img, spec["sub"], (int(w * 0.025) + tw + 30, y), cv2.FONT_HERSHEY_SIMPLEX,
                    bh / 140.0, fg, 2, cv2.LINE_AA)
    return bh


def draw(frame: np.ndarray, info, fps: Optional[float] = None, countdown: Optional[float] = None) -> np.ndarray:
    img = frame.copy()
    if info is None:                                   # 시작 대기(카운트다운) 화면
        _big_banner(img, banner_spec(None, countdown))
        return img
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

    top = _big_banner(img, banner_spec(info))
    _text(img, f"t={info.t:5.1f}s  state={info.state.value}", (12, top + 34), STATE_COLOR.get(info.state, (255, 255, 255)), 0.85)
    line2 = f"S1 {'RUN' if info.detector_ran else 'skip'}  motion={info.motion:.3f}"
    if fps is not None:
        line2 += f"  {fps:4.1f} fps"
    _text(img, line2, (12, top + 64), (220, 220, 220), 0.65)
    _event_log(img, getattr(info, "events", None) or [], top=top)
    _route_strip(img, info)
    return img


def _route_strip(img: np.ndarray, info) -> None:
    """하단 한 줄: 판정 경로 (바로 결론 / 상위 판정 / 보류) — 가산점 항목의 '판정 경로' 표시."""
    h, w = img.shape[:2]
    if info.judging:
        s_ = "path: light (clothes color) -> heavy (VLM) if ambiguous ... running"
    elif info.outcome is not None:
        o = info.outcome
        if o.path == JudgePath.FAST:
            route = "FAST: light only (decided at once)"
        elif o.path == JudgePath.ESCALATE:
            route = "ESCALATE: light ambiguous -> heavy (VLM)"
        else:
            route = PATH_TEXT.get(o.path, o.path.value)
        s_ = f"[{o.policy}] {o.verdict.value}  path: {route}"
        if o.light is not None and o.light.distance == o.light.distance:
            s_ += f"  |  light d={o.light.distance:.2f}"
            if o.heavy is not None:
                s_ += f"  |  heavy {o.heavy.verdict.value} ({o.heavy.latency_ms / 1000:.1f}s)"
    else:
        return
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - 40), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    _text(img, s_, (14, h - 13), (230, 230, 230), 0.6)
