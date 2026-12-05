"""터미널 리포트 — 클립 처리 과정을 공지 7·10쪽의 흐름(EMPTY → PLACED → OWNER_AWAY → TAKEN → 판정)대로 보여준다.

    LivePrinter   : 이벤트가 생기는 즉시 한 줄씩 출력 (시각 · 상태 · 이벤트)
    clip_summary  : 클립이 끝나면 S3 판정 과정 + 최종 판정 박스 + 실험군 비교 + 비용
    batch_summary : 여러 클립 처리 후 한 장짜리 결과표 (라벨이 있으면 정답 여부까지)

터미널이면 색을 쓰고(파이프·파일이면 자동으로 끔), 한글 폭(2칸)을 계산해 열을 맞춘다.
"""
from __future__ import annotations

import os
import sys
import unicodedata
from typing import Any, Dict, List, Optional, TextIO

# ---------------------------------------------------------------------- style
_COLORS = {"reset": "0", "bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34",
           "magenta": "35", "cyan": "36", "gray": "90", "bred": "1;97;41", "bgreen": "1;97;42", "byellow": "1;30;43"}


def _use_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


class Style:
    def __init__(self, stream: TextIO = sys.stdout):
        self.on = _use_color(stream)

    def __call__(self, text: str, *styles: str) -> str:
        if not self.on or not styles:
            return text
        return "".join(f"\033[{_COLORS[s]}m" for s in styles) + text + "\033[0m"


def dw(s: str) -> int:
    """터미널 표시 폭 (한글 등 전각 = 2칸)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def pad(s: str, width: int) -> str:
    return s + " " * max(0, width - dw(s))


# ---------------------------------------------------------------------- vocabulary
STATE_KO = {"INIT": "준비", "EMPTY": "EMPTY", "PLACED": "PLACED", "OWNER_AWAY": "OWNER_AWAY", "TAKEN": "TAKEN"}
STATE_COLOR = {"INIT": "gray", "EMPTY": "gray", "PLACED": "green", "OWNER_AWAY": "yellow", "TAKEN": "red"}
VERDICT_KO = {"THEFT": "도난 (THEFT)", "OWNER": "도난 아님 (OWNER)", "UNKNOWN": "판정 보류 (UNKNOWN)"}
VERDICT_STYLE = {"THEFT": "bred", "OWNER": "bgreen", "UNKNOWN": "byellow"}
PATH_KO = {"fast": "경량 판정으로 바로 결론", "escalate": "상위 판정 호출", "light_forced": "경량 판정 강제 결론(B1)",
           "track": "주인 track이 직접 가져감", "no_owner": "주인/반출자 정보 부족", "no_event": "반출 이벤트 없음"}
PATH_SHORT = {"fast": "바로 결론 (경량)", "escalate": "상위 판정 (VLM/ReID)", "light_forced": "경량 강제 결론 (B1)",
              "track": "주인 track이 회수", "no_owner": "주인 정보 부족", "no_event": "반출 없음",
              "error": "처리 오류 → 보류"}
OUTCOME_KO = {"correct": "✔ 정답", "unknown": "△ 보류", "false_alarm": "✘ 오경보", "miss": "✘ 놓침",
              "wrong_time": "✘ 시각오차"}
FLAG_KO = {"dark": "어두운 옷", "few_crops": "crop 부족", "truncated": "몸 일부만 보임",
           "no_features": "특징 없음", "unstable": "crop 조합에 따라 결론이 갈림"}
REASON_KO = {"gone": "화면 밖", "far": "물건에서 멀어짐", "no_owner": "주인 미등록"}


def _tid(v: Any) -> str:
    return "?" if v is None else f"#{v}"


def event_text(ev: Dict[str, Any]) -> (str, str):
    """이벤트 → (설명, 색)."""
    k = ev["kind"]
    if k == "monitor_start":
        unk = ev.get("bg_unknown") or 0.0
        note = f" (시작부터 사람에 가려진 {unk * 100:.0f}%는 사람이 비킨 뒤 채움)" if unk > 0.001 else ""
        return f"감시 시작 — 빈 화면 기준 {ev.get('bg_sec', 0):.0f}초 수집 완료{note}", "gray"
    if k == "person_enter":
        return f"사람 등장 {_tid(ev.get('track'))}", "cyan"
    if k == "person_exit":
        return f"사람 퇴장 {_tid(ev.get('track'))}", "gray"
    if k == "placed":
        return (f"물체 놓임 (정지 시작 {ev.get('t_appear', ev['t']):.1f}s) → 주인 등록 {_tid(ev.get('owner_id'))}",
                "green")
    if k == "owner_away":
        return f"주인 이탈 — {REASON_KO.get(ev.get('reason'), ev.get('reason'))}", "yellow"
    if k == "occluded":
        return "물체가 사람에게 가려짐 (있음/없음 판단 보류)", "gray"
    if k == "visible":
        return "가림 해제", "gray"
    if k == "absent_start":
        return f"물체 사라짐 감지 — {ev.get('debounce', 0):.1f}초 유지되면 반출 확정", "magenta"
    if k == "absent_cancel":
        return "물체 다시 확인 → 사라짐 취소", "gray"
    if k == "taken":
        same = " (주인과 같은 track)" if ev.get("same_track") else ""
        if ev.get("at_clip_end"):
            same += " [영상 종료로 확정]"
        fix = (f" (가림 보정 전 {ev['t_take_fsm']:.1f}s)" if ev.get("t_take_fsm") is not None
               and abs(ev["t_take_fsm"] - ev.get("t_take", 0)) >= 0.3 else "")
        return (f"반출 확정 — 반출자 {_tid(ev.get('taker_id'))}{same}, 반출 시각 추정 {ev.get('t_take', 0):.1f}s{fix}",
                "red")
    if k == "object_refined":
        return f"물체 영역 보정 — 주인이 떠난 뒤에도 남은 부분만 ({ev.get('kept', 0) * 100:.0f}%), 그림자 등 제외", "gray"
    if k == "candidate_rejected":
        return "사람 없이 생긴 정지 변화 → 물건 아님, 배경으로 흡수 (조명 변화·화면 끝에 걸친 몸 등)", "gray"
    if k == "judged":
        o = next(iter(ev.get("outcomes", {}).values()), {})
        v = o.get("verdict", "?")
        when = f", 도난 시각 {ev['t_take']:.1f}s" if v == "THEFT" and ev.get("t_take") is not None else ""
        return (f"S3 판정 완료 → {VERDICT_KO.get(v, v)}{when} ({PATH_KO.get(o.get('path', ''), o.get('path', ''))})",
                "red" if v == "THEFT" else "green" if v == "OWNER" else "yellow")
    if k == "judge_error":
        return f"S3 판정 오류: {ev.get('error', '')}", "red"
    if k == "returned":
        if ev.get("moved"):
            return f"물체가 원래 자리 근처로 돌아옴 ({ev.get('shift_px', 0):.0f}px 이동) → 반출 취소", "green"
        return "물체가 제자리로 돌아옴 → 반출 취소", "green"
    return k, ""


# ---------------------------------------------------------------------- live
class LivePrinter:
    """ClipProcessor(on_event=...)에 넘기면 이벤트를 즉시 한 줄씩 출력."""

    def __init__(self, stream: TextIO = sys.stdout):
        self.out = stream
        self.s = Style(stream)

    def header(self, name: str, info: str, index: str = "") -> None:
        s = self.s
        line = "━" * 78
        self.out.write("\n" + s(line, "blue") + "\n")
        self.out.write(" " + s(f"{index}{name}", "bold") + "   " + s(info, "gray") + "\n")
        self.out.write(s(line, "blue") + "\n")
        self.out.write(s(f"  {pad('시각', 8)}  {pad('상태', 11)}  이벤트", "dim") + "\n")
        self.out.flush()

    def __call__(self, ev: Dict[str, Any]) -> None:
        s = self.s
        text, color = event_text(ev)
        st = ev.get("state", "")
        state = s(pad(STATE_KO.get(st, st), 11), STATE_COLOR.get(st, ""))
        t_str = s("%6.2fs" % ev["t"], "bold")
        body = s(text, color) if color else text
        self.out.write(f"  {t_str}  {state}  {body}\n")
        self.out.flush()


# ---------------------------------------------------------------------- clip summary
def _main_policy(results: Dict[str, Any]) -> str:
    for p in ("P", "B3", "B2", "B1"):
        if p in results:
            return p
    return next(iter(results))


def _judgment_lines(take_ev: Dict[str, Any], policy: str, s: Style) -> List[str]:
    o = take_ev.get("outcomes", {}).get(policy)
    if not o:
        return []
    lines = [s(f"  S3 판정 [{policy}]", "bold")]
    if o["light_d"] is not None:
        flags = (f"  (주의: {', '.join(FLAG_KO.get(f, f) for f in o['light_flags'])})"
                 if o.get("light_flags") else "")
        rng = o.get("light_range")
        rng = f"  [crop 조합별 {rng[0]:.2f}~{rng[1]:.2f}]" if rng else ""
        lines.append(f"    경량 판정 (옷 색 히스토그램)  거리 {o['light_d']:.3f}{rng}{flags}")
    h = o.get("heavy")
    if h:
        extra = ""
        if h.get("n_views", 1) > 1:
            extra += f", crop 묶음 {h['n_views']}개 조합"
        if h.get("differences") not in (None, "", "none"):
            extra += f", 다른 속성: {h['differences']}"
        lines.append(f"    상위 판정 ({_heavy_name(h)})  점수 {h['score']:.3f} → {h['verdict']}  "
                     f"[{h['ms']:.0f} ms{extra}]")
    lines.append(f"    경로: {PATH_KO.get(o['path'], o['path'])}")
    return lines


def _heavy_name(h: Dict[str, Any]) -> str:
    if "mode" in h:
        return f"VLM {h['mode']}"
    if "n_owner" in h and "sim_max" in h:
        return "ReID 유사도"
    return "상위"


def verdict_box(verdict: str, t_take: Optional[float], s: Style) -> List[str]:
    text = f"  최종 판정 :  {VERDICT_KO.get(verdict, verdict)}"
    if verdict == "THEFT" and t_take is not None:
        text += f"    도난 시각 {t_take:.1f}s"
    elif t_take is not None:
        text += f"    반출 시각 {t_take:.1f}s"
    text += "  "
    w = dw(text)
    return ["  " + s("┏" + "━" * w + "┓", "bold"),
            "  " + s("┃", "bold") + s(text, VERDICT_STYLE.get(verdict, "bold")) + s("┃", "bold"),
            "  " + s("┗" + "━" * w + "┛", "bold")]


def clip_summary(results: Dict[str, Any], label: Optional[Any] = None, stream: TextIO = sys.stdout,
                 t_tol: float = 1.0) -> None:
    """results: {policy: ClipResult}. label: evaluate.Label (있으면 정답 비교)."""
    s = Style(stream)
    main = _main_policy(results)
    r = results[main]
    out: List[str] = [s("  " + "─" * 76, "gray")]
    takes = [e for e in r.events if e["kind"] == "taken"]
    judged = [e for e in r.events if e["kind"] == "judged"]
    if takes and "outcomes" not in takes[-1] and judged:   # 실시간 모드: 판정 결과는 나중 이벤트로 옴
        takes[-1] = dict(takes[-1], outcomes=judged[-1]["outcomes"])
    if takes:
        out += _judgment_lines(takes[-1], main, s)
        if r.detail.get("n_cancelled"):
            out.append(s(f"    (반출 {r.detail['n_takes']}회 중 {r.detail['n_cancelled']}회는 제자리 복귀로 취소)", "gray"))
    else:
        out.append(s("  S3 판정: 반출 이벤트가 없어 실행하지 않음 → 도난 아님", "gray"))
    out.append("")
    out += verdict_box(r.verdict, r.t_take, s)

    if len(results) > 1:
        cmp_ = "   ".join(f"{p}={res.verdict}" + (f"@{res.t_take:.1f}s" if res.t_take is not None else "")
                          + f"(상위 {res.heavy_calls}회)" for p, res in results.items())
        out.append("  실험군  " + cmp_)
    if label is not None:
        out.append("  " + _label_line(r, label, s, t_tol))

    fps = r.detail.get("fps") or 30.0
    frames = max(1, r.frames)
    s1_runs = max(1, r.yolo_runs)
    wall = r.detail.get("wall_ms", r.total_ms) / 1e3
    dur = frames / fps
    out.append(s(f"  비용    S0 {r.cost_ms.get('s0', 0) / frames:.1f} ms/프레임 · "
                 f"S1 {r.cost_ms.get('s1', 0) / s1_runs:.0f} ms × {r.yolo_runs}회 ({100 * r.yolo_runs / frames:.0f}% 프레임) · "
                 f"상위 판정 {r.heavy_calls}회 · 처리 {wall:.1f}s / 영상 {dur:.1f}s ({dur / max(wall, 1e-6):.1f}× 실시간)",
                 "gray"))
    stream.write("\n".join(out) + "\n")
    stream.flush()


def display_outcome(verdict: str, t_take: Optional[float], label: Any, t_tol: float = 1.0):
    """화면 표시용 채점. 도난 클립인데 라벨 시각이 아직 비어 있으면(autolabel 전) 판정만 비교한다."""
    from .config import ScoreCfg
    from .evaluate import score_clip

    if label.answer == "THEFT" and label.t_take is None and verdict == "THEFT":
        return "correct", None
    outcome, _, dt = score_clip(verdict, t_take, label, ScoreCfg(t_tol=t_tol))
    return outcome, dt


def _label_line(r: Any, label: Any, s: Style, t_tol: float) -> str:
    outcome, dt = display_outcome(r.verdict, r.t_take, label, t_tol)
    gt = f"{label.answer}" + (f" @{label.t_take:.1f}s" if label.t_take is not None else "")
    mark = {"correct": s("✔ 정답", "green", "bold"), "unknown": s("△ 보류(부분 점수)", "yellow"),
            "false_alarm": s("✘ 오경보", "red", "bold"), "miss": s("✘ 도난 놓침", "red", "bold"),
            "wrong_time": s(f"✘ 시각 오차 {dt if dt is not None else float('nan'):.1f}s > {t_tol:.0f}s", "red", "bold")}[outcome]
    return f"정답    {gt}  → {mark}"


# ---------------------------------------------------------------------- batch
def batch_summary(rows: List[Dict[str, Any]], stream: TextIO = sys.stdout) -> None:
    """rows: [{clip, verdict, t_take, path, gt, outcome}] — 여러 클립 처리 후 결과표."""
    if not rows:
        return
    s = Style(stream)
    cols = [("클립", 22), ("판정", 9), ("시각", 7), ("경로", 24), ("정답", 12), ("결과", 10)]
    head = "  ".join(pad(n, w) for n, w in cols)
    lines = ["", s("━" * 92, "blue"), s(" 전체 결과", "bold"), s("━" * 92, "blue"), s(" " + head, "dim")]
    for r in rows:
        v = r["verdict"]
        vc = {"THEFT": "red", "OWNER": "green", "UNKNOWN": "yellow"}.get(v, "")
        res_key = r.get("outcome")
        res = OUTCOME_KO.get(res_key, "-")
        rc = {"correct": "green", "unknown": "yellow"}.get(res_key, "red" if res_key else "")
        cells = [pad(r["clip"][:22], 22), s(pad(v, 9), vc), pad(r["t_take"], 7), pad(PATH_SHORT.get(r["path"], r["path"]), 24),
                 pad(r.get("gt") or "-", 12), s(pad(res, 10), rc) if rc else pad(res, 10)]
        lines.append(" " + "  ".join(cells))
    scored = [r for r in rows if r.get("outcome")]
    if scored:
        ok = sum(r["outcome"] == "correct" for r in scored)
        lines.append(s(f"\n 정답 {ok}/{len(scored)}  (보류 {sum(r['outcome'] == 'unknown' for r in scored)}, "
                       f"오경보 {sum(r['outcome'] == 'false_alarm' for r in scored)}, "
                       f"놓침 {sum(r['outcome'] == 'miss' for r in scored)}, "
                       f"시각 오차 {sum(r['outcome'] == 'wrong_time' for r in scored)})", "bold"))
    stream.write("\n".join(lines) + "\n")
    stream.flush()
