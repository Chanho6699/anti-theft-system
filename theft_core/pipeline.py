"""S0 → S1 → S2 → S3 오케스트레이션.

ClipProcessor : 한 클립(또는 라이브 스트림)의 상태를 들고 프레임마다 `process()` 호출
TheftPipeline : 모델(YOLO·상위 판정)을 한 번만 로드하고 여러 클립을 처리

여러 실험군(B1/P/B3/B2)은 같은 패스 안에서 동시에 평가한다 → S0~S2가 실험군 간에 '정확히' 동일함이 보장됨.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import cv2

from .change import ChangeDetector
from .config import Config
from .cost import CostMeter
from .detector import PersonTracker, RecordingTracker, build_tracker
from .fsm import EventFSM
from .gate import DetectorGate
from .judge import CascadeJudge, HeavyJudge
from .objects import person_mask_small
from .presence import OnlineTakeTimer
from .tracks import CropBank, TrackHistory
from .types import Detection, FsmState, JudgeOutcome, JudgePath, TakeEvent, Verdict
from .video import Frame, VideoSource, clip_id_from_path

HeavyFactory = Callable[[Config], HeavyJudge]


@dataclass
class FrameInfo:
    t: float
    state: FsmState
    dets: List[Detection]
    detector_ran: bool
    motion: float
    roi: Optional[tuple] = None
    owner_id: Optional[int] = None
    obj_status: Optional[str] = None
    outcome: Optional[JudgeOutcome] = None
    judging: bool = False                  # 실시간 모드: 반출 확정 후 S3 판정이 진행 중
    t_take: Optional[float] = None         # 마지막 반출의 추정 반출 시각
    events: List[Dict[str, Any]] = field(default_factory=list)   # 최근 이벤트 (화면 표시용)


@dataclass
class ClipResult:
    clip_id: str
    policy: str
    verdict: str
    t_take: Optional[float]
    path: str
    heavy_calls: int
    cost_ms: Dict[str, float]
    total_ms: float
    frames: int
    duration_sec: float
    yolo_runs: int
    events: List[Dict[str, Any]] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> Dict[str, Any]:
        return {"clip_id": self.clip_id, "policy": self.policy, "pred": self.verdict,
                "t_take": "-" if self.t_take is None else f"{self.t_take:.2f}", "path": self.path,
                "heavy_calls": self.heavy_calls, "yolo_runs": self.yolo_runs,
                "total_ms": round(self.total_ms, 1), "frames": self.frames}


class ClipProcessor:
    SHARED_STAGES = ("s0", "s1", "crop", "s2")

    PERSON_EXIT_SEC = 1.0  # 이 시간 이상 검출되지 않으면 '퇴장'으로 기록 (표시용)

    def __init__(self, cfg: Config, tracker: PersonTracker, cascade: CascadeJudge, policies: Sequence[str],
                 clip_id: str, frame_w: int, frame_h: int, fps: float,
                 on_event: Optional[Callable[[Dict[str, Any]], None]] = None, async_judge: bool = False):
        """on_event: 이벤트가 생길 때마다 호출 (터미널 실시간 출력용).
        async_judge: 실시간(웹캠)용. S3 판정(VLM은 수 초)을 별도 스레드에서 돌려 그동안에도 프레임 처리·화면이 멈추지 않게.
                     오프라인 평가는 재현성·비용 측정을 위해 동기 실행."""
        self.cfg, self.tracker, self.cascade = cfg, tracker, cascade
        self.on_event = on_event
        self.frame_size = (frame_w, frame_h)
        self._monitor_started = False
        self._present_people: Dict[int, float] = {}   # track id → 마지막으로 보인 시각
        self.policies = list(policies)
        self.clip_id = clip_id
        self.fps = fps
        self.meter = CostMeter()
        self.policy_meter: Dict[str, CostMeter] = {p: CostMeter() for p in self.policies}

        self.change = ChangeDetector(cfg.change, cfg.video, frame_w, frame_h, fps)
        work_hw = (self.change.work_size[1], self.change.work_size[0])
        self.work_hw = work_hw
        self.gate = DetectorGate(cfg.gate)
        self.history = TrackHistory()
        self.crops = CropBank(cfg.crop, frame_w, frame_h)
        self.fsm = EventFSM(cfg.fsm, cfg.object, work_hw, self.change.scale, frame_w, frame_h, self.history)
        self.margin_px = cfg.object.person_margin * (work_hw[0] ** 2 + work_hw[1] ** 2) ** 0.5

        self.dets: List[Detection] = []
        self.takes: List[TakeEvent] = []
        self.event_log: List[Dict[str, Any]] = []
        self.frames = 0
        self.last_t = 0.0
        self._next_b2 = 0.0
        self._init_runs = 0                      # 기준 화면 수집 중 YOLO 실행 횟수 (게이트 밖)
        self.take_timer: Optional[OnlineTakeTimer] = None
        self._last_reject_log = -1e9
        self._pool = None
        if async_judge:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s3")
        self.tracker.start_clip(clip_id)

    # ------------------------------------------------------------------
    def process(self, frame: Frame) -> FrameInfo:
        self.frames += 1
        self.last_t = frame.t
        if not self.change.ready:
            return self._process_init(frame)
        with self.meter.time("s0"):
            ch = self.change.feed(frame.image, self._person_mask())
        if not self._monitor_started:
            self._monitor_started = True
            self._log("monitor_start", frame.t, bg_sec=self.cfg.video.bg_init_sec,
                      bg_unknown=self.change.unknown_ratio)

        ran = self.gate.should_run(frame.index, ch.motion_ratio, bool(self.dets))
        if ran:
            self._run_detector(frame)
            with self.meter.time("crop"):
                self.crops.maybe_add(frame.index, frame.t, frame.image, self.dets, ch.fg_mask, self.change.scale)

        with self.meter.time("s2"):
            pmask = self._person_mask()
            events = self.fsm.update(frame.t, ch.fg_mask, pmask)

            for ev in events:
                if ev.kind in ("placed", "object_refined") or (ev.kind == "returned" and ev.data.get("moved")):
                    self.take_timer = OnlineTakeTimer(self.fsm.monitor.box_small, self.cfg.object.roi_pad,
                                                      self.change.bg_bgr, ev.t)
            if self.take_timer is not None:
                self.take_timer.add(frame.t, ch.small_bgr)

        for ev in events:
            self._on_event(ev)
        if "B2" in self.policies and self.cascade.heavy is not None and frame.t >= self._next_b2:
            self._b2_periodic(frame.t)

        last_outcome, judging, t_take = None, False, None
        if self.takes and not self.takes[-1].cancelled:
            tk = self.takes[-1]
            last_outcome = tk.outcomes.get(self.policies[0])
            judging, t_take = last_outcome is None, tk.t_take
        obs = self.fsm.last_obs
        return FrameInfo(frame.t, self.fsm.state, self.dets, ran, ch.motion_ratio, self.fsm.roi,
                         self.fsm.owner_id, obs.status if obs else None, last_outcome, judging, t_take,
                         self.event_log[-12:])

    def _process_init(self, frame: Frame) -> FrameInfo:
        """기준 화면 수집 구간. 사람이 처음부터(또는 이 구간에 불쑥) 있을 수 있으므로 검출도 돌려
        사람 영역을 기준 화면에서 빼고, 주인 후보 기록(history)도 이때부터 쌓는다."""
        ran = (frame.index % max(1, self.cfg.gate.init_stride)) == 0
        if ran:
            self._init_runs += 1
            self._run_detector(frame)
        with self.meter.time("s0"):
            self.change.feed(frame.image, self._person_mask())
        return FrameInfo(frame.t, FsmState.INIT, self.dets, ran, 0.0)

    def _run_detector(self, frame: Frame) -> None:
        with self.meter.time("s1"):
            self.dets = self.tracker.track(frame.image, frame.index)
        self.history.update(frame.t, self.dets)
        self._update_people(frame.t)

    def _person_mask(self):
        return person_mask_small(self.work_hw, [d.box for d in self.dets], self.change.scale, self.margin_px)

    # ------------------------------------------------------------------ events
    def _log(self, kind: str, t: float, **data) -> Dict[str, Any]:
        log = {"kind": kind, "t": round(t, 3), "state": self.fsm.state.value}
        log.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in data.items()})
        self.event_log.append(log)
        if self.on_event is not None:
            self.on_event(log)
        return log

    def _update_people(self, t: float) -> None:
        """사람 등장/퇴장 기록 (표시용). track id 기준이라 가림 후 새 id가 붙으면 재등장으로 보일 수 있다."""
        for d in self.dets:
            if d.track_id not in self._present_people:
                self._log("person_enter", t, track=d.track_id)
            self._present_people[d.track_id] = t
        for tid, last in list(self._present_people.items()):
            if t - last > self.PERSON_EXIT_SEC:
                del self._present_people[tid]
                self._log("person_exit", t, track=tid, last_seen=last)  # 시간 순서 유지: 확정 시각으로 기록

    def _refine_take_time(self, ev) -> None:
        """반출 시각 보정 — 두 추정이 서로 다른 상황에서 틀리므로, 크게 어긋날 때만 존재 인증 값을 쓴다.
        - FSM(전경 기반): 가방·그림자 등 사람 아닌 것이 물건 자리를 덮으면 '아직 있음'으로 속는다 (실측 c009 +3.3s)
        - 존재 인증(템플릿 기반): 물건을 들기 전에 끌어당기면 '이미 사라짐'으로 속는다 (실측 c010·c011 −1.5s)
        → 존재 인증이 'FSM이 본 마지막 시각보다 refine_override_sec 넘게 앞서 사라짐'이라 할 때만 FSM이 속은 것으로 본다.
          실측(35클립): 속은 경우 +2.8·+3.3s / 나머지 20건 ≤ +0.13s → 도난 18건 모두 ±1s 안"""
        if self.take_timer is None or not self.cfg.fsm.refine_take_time:
            return
        with self.meter.time("s2"):
            est = self.take_timer.estimate()
        if est is not None:   # 근거 기록 (보고서·규칙 비교용)
            ev.data.update({"presence_last_seen": est.t_last_seen, "presence_absent": est.t_absent,
                            "presence_raw": est.t_raw})
        fsm_fooled = (est is not None and est.t_last_seen is not None and ev.data.get("last_present") is not None
                      and ev.data["last_present"] - est.t_last_seen > self.cfg.fsm.refine_override_sec)
        ev.data["t_take_fsm"] = ev.data["t_take"]
        if fsm_fooled and self.take_timer.t_placed <= est.t_take <= ev.t:
            ev.data["t_take"] = est.t_take

    def _on_event(self, ev) -> None:
        if ev.kind == "taken":
            self._refine_take_time(ev)
        if ev.kind == "candidate_rejected":
            self.change.absorb(ev.data.pop("mask"))
            if ev.t - self._last_reject_log < 1.0:      # 같은 변화가 매 프레임 반복되므로 표시는 1초에 한 번
                return
            self._last_reject_log = ev.t
        log = {"kind": ev.kind, "t": round(ev.t, 3)}
        log.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.data.items() if k != "roi"})
        if ev.kind == "placed":
            log["roi"] = [round(v, 1) for v in ev.data["roi"]]
        elif ev.kind == "taken" and self._pool is not None:
            d = ev.data
            take = TakeEvent(d["t_take"], ev.t, d["owner_id"], d["taker_id"], d["same_track"])
            self.takes.append(take)                       # 판정 전: outcomes 비어 있음
            log["judging"] = True
            self._pool.submit(self._judge_async, ev, take)
        elif ev.kind == "taken":
            take = self._judge_take(ev)
            self.takes.append(take)
            log["outcomes"] = self._outcomes_log(take)
        elif ev.kind == "returned" and self.takes:
            self.takes[-1].cancelled = True
        kind, t = log.pop("kind"), log.pop("t")
        self._log(kind, t, **log)

    def _judge_async(self, ev, take: TakeEvent) -> None:
        try:
            take.outcomes = self._judge_take(ev).outcomes
            self._log("judged", self.last_t, t_take=take.t_take, outcomes=self._outcomes_log(take))
        except Exception as e:  # 판정 실패가 실시간 루프를 죽이지 않게
            self._log("judge_error", self.last_t, error=repr(e))

    @staticmethod
    def _outcomes_log(take: TakeEvent) -> Dict[str, Any]:
        return {p: {"verdict": o.verdict.value, "path": o.path.value,
                    "light_d": None if o.light is None else round(o.light.distance, 4),
                    "light_flags": None if o.light is None else o.light.flags,
                    "light_range": None if o.light is None else o.light.spread,
                    "heavy": None if o.heavy is None else
                    {"verdict": o.heavy.verdict.value, "score": round(o.heavy.score, 4),
                     "ms": round(o.heavy.latency_ms, 1), **o.heavy.detail}}
                for p, o in take.outcomes.items()}

    def _judge_take(self, ev) -> TakeEvent:
        d = ev.data
        take = TakeEvent(d["t_take"], ev.t, d["owner_id"], d["taker_id"], d["same_track"])
        # 주인 = 등록된 track의 전체 crop, 반출자 = 반출 직전 taker_window_sec ~ 확정 시점 crop (없으면 전체)
        # ('들기 전 모습만' 쓰는 안은 35클립에서 점수가 낮아져(33.0 → 32.5) 채택하지 않음)
        owner_crops = self.crops.get(take.owner_id)
        taker_crops = (self.crops.get(take.taker_id, take.t_take - self.cfg.fsm.taker_window_sec, ev.t)
                       or self.crops.get(take.taker_id))

        memo: Dict[str, Any] = {}
        for p in self.policies:
            if take.same_track:
                out = JudgeOutcome(p, Verdict.OWNER, JudgePath.TRACK)
            elif take.owner_id is None or take.taker_id is None or not owner_crops or not taker_crops:
                out = JudgeOutcome(p, Verdict.UNKNOWN, JudgePath.NO_OWNER)
            else:
                out = self.cascade.judge(p, owner_crops, taker_crops, memo, self.crops.get(take.taker_id))
            pm = self.policy_meter[p]
            pm.add("light", out.light_ms, 1 if out.light is not None else 0)
            if out.heavy is not None:
                pm.add("heavy", out.heavy_ms)
            take.outcomes[p] = out
        return take

    def _b2_periodic(self, t: float) -> None:
        self._next_b2 = t + self.cfg.cascade.b2_interval_sec
        crops = [c for c in (self.crops.latest(d.track_id) for d in self.dets) if c is not None]
        if not crops:
            return
        t0 = time.perf_counter()
        n = self.cascade.heavy.observe(crops)
        self.policy_meter["B2"].add("heavy_periodic", (time.perf_counter() - t0) * 1e3, n)

    # ------------------------------------------------------------------ result
    def finalize(self) -> Dict[str, ClipResult]:
        for ev in self.fsm.flush(self.last_t):   # 클립 끝 직전 반출 (debounce 미완료)
            self._on_event(ev)
        if self._pool is not None:
            self._pool.shutdown(wait=True)       # 진행 중인 판정을 마저 끝냄
        self.tracker.end_clip()
        shared = {k: self.meter.ms[k] for k in self.SHARED_STAGES}
        active = [tk for tk in self.takes if not tk.cancelled]
        results: Dict[str, ClipResult] = {}
        for p in self.policies:
            pm = self.policy_meter[p]
            cost = dict(shared)
            cost.update({k: pm.ms[k] for k in pm.ms})
            heavy_calls = pm.calls.get("heavy", 0) + pm.calls.get("heavy_periodic", 0)
            if active and p in active[-1].outcomes:
                tk = active[-1]
                out = tk.outcomes[p]
                verdict, path, t_take = out.verdict.value, out.path.value, tk.t_take
            else:
                verdict, path, t_take = Verdict.OWNER.value, JudgePath.NO_EVENT.value, None
            results[p] = ClipResult(
                clip_id=self.clip_id, policy=p, verdict=verdict, t_take=t_take, path=path,
                heavy_calls=heavy_calls, cost_ms={k: round(v, 2) for k, v in cost.items()},
                total_ms=sum(cost.values()), frames=self.frames, duration_sec=self.last_t,
                yolo_runs=self.gate.runs + self._init_runs, events=self.event_log,
                detail={"n_takes": len(self.takes), "n_cancelled": len(self.takes) - len(active),
                        "gate_skips": self.gate.skips, "fps": self.fps, "size": list(self.frame_size),
                        "policies": self.policies})
        return results


class TheftPipeline:
    def __init__(self, cfg: Config, heavy_factory: Optional[HeavyFactory] = None,
                 policies: Optional[Sequence[str]] = None, record_tracks: bool = False,
                 heavy: Optional[HeavyJudge] = None, tracker: Optional[PersonTracker] = None):
        """heavy / tracker 를 넘기면 재사용 (sweep에서 모델을 매번 다시 로드하지 않기 위해)."""
        self.cfg = cfg
        self.policies = list(policies or cfg.cascade.policies)
        if tracker is None:
            tracker = build_tracker(cfg.detector)
            inner = tracker
            if hasattr(inner, "warmup"):
                inner.warmup()
        if record_tracks:
            tracker = RecordingTracker(tracker, cfg.detector.cache_dir)
        self.tracker = tracker

        if heavy is None and any(p != "B1" for p in self.policies):
            if heavy_factory is None:
                raise ValueError("policies other than B1 need a heavy judge factory")
            heavy = heavy_factory(cfg)
            heavy.warmup()
        self.heavy = heavy
        self.cascade = CascadeJudge(cfg, heavy)

    def new_processor(self, clip_id: str, w: int, h: int, fps: float,
                      on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
                      async_judge: bool = False) -> ClipProcessor:
        return ClipProcessor(self.cfg, self.tracker, self.cascade, self.policies, clip_id, w, h, fps, on_event,
                             async_judge)

    def run_clip(self, path: Path, video_out: Optional[Path] = None, crops_dir: Optional[Path] = None,
                 on_event: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, ClipResult]:
        from .viz import draw

        clip_id = clip_id_from_path(path)
        writer = None
        t_wall = time.perf_counter()
        with VideoSource(str(path), self.cfg.video.max_seconds) as src:
            proc = self.new_processor(clip_id, src.width, src.height, src.fps, on_event)
            if video_out is not None:
                video_out.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (src.width, src.height))
            for frame in src:
                info = proc.process(frame)
                if writer is not None:
                    writer.write(draw(frame.image, info))
        if writer is not None:
            writer.release()
        results = proc.finalize()
        wall_ms = (time.perf_counter() - t_wall) * 1e3
        for r in results.values():
            r.detail["wall_ms"] = round(wall_ms, 1)
        if crops_dir is not None:
            self._dump_crops(proc, crops_dir / clip_id)
        return results

    @staticmethod
    def _dump_crops(proc: ClipProcessor, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for tid, crops in proc.crops.all_tracks().items():
            for c in crops:
                ok, buf = cv2.imencode(".jpg", c.image)  # cv2.imwrite는 Windows 한글 경로에서 조용히 실패
                if ok:
                    (out_dir / f"id{tid:03d}_t{c.t:06.2f}.jpg").write_bytes(buf.tobytes())


def result_to_json(r: ClipResult) -> Dict[str, Any]:
    return asdict(r)
