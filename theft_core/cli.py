"""공통 CLI. 각 안의 run.py가 `main(plan_name, heavy_factory, default_config)`로 호출한다.

  offline      녹화 클립 처리 → 실험군(B1/P/B3/B2)별 예측 + (labels가 있으면) 평가 리포트
  cache-tracks Jetson에서 YOLO 추적 결과를 저장 → 노트북에서 detector.backend=cache 로 재생
  sweep        ablation: 설정 하나만 여러 값으로 바꿔 전체 클립 재실행 → 표 + 그래프
  eval         예측 CSV를 labels.csv로 채점
  bench-heavy  상위 판정 1회 비용 실측
  live         웹캠 실시간 데모 (가산점) — FSM 상태 · 판정 경로 · fps 오버레이
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from .config import Config
from .evaluate import evaluate, load_labels, markdown_report
from .judge.base import HeavyJudge
from .pipeline import ClipResult, TheftPipeline, result_to_json

HeavyFactory = Callable[[Config], HeavyJudge]
VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov")
PLAN_TITLE = {"plan2_vlm": "2안 · 상위 판정 VLM(Gemma-4-E2B)", "plan1_reid": "1안 · 상위 판정 ReID(OSNet-AIN)"}


class quiet_native:
    """모델 로딩 동안 TensorRT·ultralytics가 터미널에 직접 찍는 로그(C 레벨 stdout/stderr)를 임시 파일로 돌린다.
    로딩이 실패하면 숨겼던 로그를 그대로 보여 준다 (오류를 감추지 않음)."""

    def __enter__(self):
        import os
        import tempfile
        sys.stdout.flush(); sys.stderr.flush()
        self._tmp = tempfile.TemporaryFile()
        self._saved = [os.dup(1), os.dup(2)]
        os.dup2(self._tmp.fileno(), 1); os.dup2(self._tmp.fileno(), 2)
        return self

    def __exit__(self, exc_type, exc, tb):
        import os
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(self._saved[0], 1); os.dup2(self._saved[1], 2)
        for fd in self._saved:
            os.close(fd)
        if exc_type is not None:
            self._tmp.seek(0)
            sys.stderr.write(self._tmp.read().decode("utf-8", "replace"))
        self._tmp.close()
        return False


def build_pipeline(cfg: Config, factory, policies, plan: str, **kw) -> "TheftPipeline":
    """모델 로딩(YOLO TensorRT + 상위 판정)을 진행 표시와 함께."""
    from .report import Style
    s = Style(sys.stdout)
    heavy = "필요 없음 (B1만)" if all(p == "B1" for p in policies) else PLAN_TITLE.get(plan, plan).split("상위 판정 ")[-1]
    print(s(f" 모델 준비 중 … YOLO {Path(str(cfg.detector.model)).name} · 상위 판정 {heavy}", "gray"), flush=True)
    t0 = time.perf_counter()
    with quiet_native():
        pipe = TheftPipeline(cfg, factory, policies, **kw)
    print(s(f" 모델 준비 완료 ({time.perf_counter() - t0:.1f}s)", "gray"), flush=True)
    return pipe


# ---------------------------------------------------------------------- helpers
def collect_clips(specs: List[str]) -> List[Path]:
    out: List[Path] = []
    for s in specs:
        p = Path(s)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXT)
        else:
            out += sorted(Path(m) for m in glob.glob(s)) or ([p] if p.exists() else [])
    seen, uniq = set(), []
    for p in out:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            uniq.append(p)
    if not uniq:
        sys.exit(f"영상을 찾지 못했습니다: {' '.join(specs)}  (mp4·mkv·avi·mov 파일 또는 그런 파일이 든 폴더를 지정)")
    return uniq


def make_run_dir(base: str, plan: str, tag: Optional[str]) -> Path:
    name = tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    d = Path(base) / plan / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_predictions(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _video_info(path: Path) -> str:
    import cv2
    cap = cv2.VideoCapture(str(path))
    w, h, fps, n = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0, int(cap.get(7))
    cap.release()
    if w <= 0 or h <= 0:                       # 열지 못한 영상 (OpenCV 버전에 따라 0 또는 -1)
        return "영상을 열 수 없음"
    return f"{w}x{h} · {fps:.0f}fps · {n / fps:.1f}s"


def _display_labels(labels_path: Optional[Path], clips: List[Path]) -> Dict:
    """표시용 정답: --labels 가 없으면 클립 폴더의 labels.csv를 자동으로 찾는다 (t_take가 빈 칸이면 시각 비교 없음)."""
    paths = [labels_path] if labels_path else sorted({c.parent / "labels.csv" for c in clips})
    out: Dict = {}
    for p in paths:
        if p is not None and p.exists():
            try:
                out.update(load_labels(p))
            except (KeyError, ValueError):
                pass
    return out


def auto_labels(labels_path: Optional[Path], clips: List[Path]) -> Optional[Path]:
    """--labels 가 없으면 클립 폴더의 labels.csv 를 채점에도 쓴다 (폴더가 하나일 때)."""
    if labels_path is not None:
        return labels_path
    found = sorted({c.parent / "labels.csv" for c in clips if (c.parent / "labels.csv").exists()})
    return found[0] if len(found) == 1 else None


def write_answer_csv(path: Path, results: List[ClipResult], clips: List[Path]) -> None:
    """labels.csv와 같은 형식의 판정 결과 (clip_id,type,answer,t_take) — 정답 파일과 바로 비교할 수 있게."""
    from datatools.labels import parse_name
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "type", "answer", "t_take"])
        for r, c in zip(results, clips):
            info = parse_name(c.stem) or {}
            w.writerow([r.clip_id, info.get("type", "-"), r.verdict, "-" if r.t_take is None else f"{r.t_take:.1f}"])


def failed_results(clip: Path, policies: List[str], error: Exception) -> Dict[str, ClipResult]:
    """처리하지 못한 영상 → 모든 실험군 UNKNOWN (판정 보류는 공지 채점상 부분 점수, 오답보다 높다)."""
    from .video import clip_id_from_path
    msg = f"{type(error).__name__}: {error}"
    return {p: ClipResult(clip_id=clip_id_from_path(clip), policy=p, verdict="UNKNOWN", t_take=None, path="error",
                          heavy_calls=0, cost_ms={}, total_ms=0.0, frames=0, duration_sec=0.0, yolo_runs=0,
                          events=[], detail={"error": msg}) for p in policies}


def run_offline(cfg: Config, clips: List[Path], pipeline: TheftPipeline, run_dir: Path,
                labels_path: Optional[Path], save_video: bool, quiet: bool = False) -> Dict[str, Dict]:
    from .report import LivePrinter, batch_summary, clip_summary, display_outcome
    from .video import clip_id_from_path

    by_policy: Dict[str, List[ClipResult]] = {p: [] for p in pipeline.policies}
    (run_dir / "clips").mkdir(exist_ok=True)
    display_labels = _display_labels(labels_path, clips)
    printer = LivePrinter()
    table = []
    t_batch = time.perf_counter()
    for i, clip in enumerate(clips, 1):
        vout = run_dir / "videos" / f"{clip.stem}_debug.mp4" if save_video else None
        if not quiet:
            printer.header(clip.name, _video_info(clip), f"[{i}/{len(clips)}] ")
        failed = None
        try:
            res = pipeline.run_clip(clip, vout, run_dir / "crops" if cfg.output.save_crops else None,
                                    on_event=None if quiet else printer)
        except Exception as e:      # 영상 하나의 문제(깨진 파일·코덱·처리 오류)로 전체 실행이 멈추지 않게
            failed = e
            res = failed_results(clip, list(pipeline.policies), e)
        for p, r in res.items():
            by_policy[p].append(r)
        (run_dir / "clips" / f"{clip.stem}.json").write_text(
            json.dumps({p: result_to_json(r) for p, r in res.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
        label = display_labels.get(clip_id_from_path(clip))
        if not quiet and failed is not None:
            print(f"  [처리 오류] {type(failed).__name__}: {failed}")
            print("  → 이 영상은 판정 보류(UNKNOWN)로 기록하고 다음 영상으로 넘어갑니다")
        elif not quiet:
            clip_summary(res, label, t_tol=cfg.score.t_tol)
        main = res["P"] if "P" in res else next(iter(res.values()))
        row = {"clip": clip.name, "verdict": main.verdict, "path": main.path,
               "t_take": "-" if main.t_take is None else f"{main.t_take:.1f}s", "gt": None, "outcome": None}
        if label is not None:
            row["gt"] = label.answer + (f" {label.t_take:.1f}s" if label.t_take is not None else "")
            row["outcome"] = display_outcome(main.verdict, main.t_take, label, cfg.score.t_tol)[0]
        table.append(row)
    wall = time.perf_counter() - t_batch
    if not quiet and len(clips) > 1:
        batch_summary(table)
    if not quiet:
        video_sec = sum(r.duration_sec for r in next(iter(by_policy.values())))
        print(f"\n 처리 시간  클립 {len(clips)}개 · 영상 {video_sec:.0f}s → {wall:.0f}s "
              f"(클립당 {wall / max(1, len(clips)):.1f}s, 실시간의 {video_sec / max(wall, 1e-6):.1f}배)")

    for p, rs in by_policy.items():
        write_predictions(run_dir / f"predictions_{p}.csv", [r.to_row() for r in rs])
    main_policy = "P" if "P" in by_policy else next(iter(by_policy))
    write_answer_csv(run_dir / "answers.csv", by_policy[main_policy], clips)

    evals: Dict[str, Dict] = {}
    if labels_path is not None:
        labels = load_labels(labels_path)
        for p, rs in by_policy.items():
            evals[p] = evaluate([r.to_row() for r in rs], labels, cfg.score)
        (run_dir / "report.md").write_text(markdown_report(evals, f"Evaluation — {run_dir.name}"), encoding="utf-8")
        (run_dir / "summary.json").write_text(json.dumps(
            {p: {"overall": e["overall"], "per_type": e["per_type"]} for p, e in evals.items()},
            ensure_ascii=False, indent=1), encoding="utf-8")
        if not quiet:
            print("\n 실험군 채점 (labels 기준, 공지 채점 규칙)")
            for p, e in evals.items():
                o = e["overall"]
                if o.get("n"):
                    print(f"  {p:3s}  점수 {o['score']:5.1f}  정확도 {o['accuracy']:.2f}  상위 판정 {o['heavy_calls']}회  "
                          f"클립당 {o['mean_ms_per_clip'] / 1000:.1f}s")
    return evals


# ---------------------------------------------------------------------- commands
def cmd_offline(args, cfg: Config, plan: str, factory: Optional[HeavyFactory]) -> None:
    from .report import Style
    s = Style(sys.stdout)
    clips = collect_clips(args.clips)
    if not clips:
        sys.exit(f"영상을 찾지 못했습니다: {' '.join(args.clips)}  (mp4/mkv/avi/mov 파일 또는 폴더)")
    policies = args.policies or cfg.cascade.policies
    labels = auto_labels(_labels(args), clips)
    run_dir = make_run_dir(cfg.output.dir, plan, args.tag)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(s("━" * 80, "blue"))
    print(s(f" 도난감지 · {PLAN_TITLE.get(plan, plan)}", "bold"))
    print(f" 영상 {len(clips)}개 · 실험군 {' '.join(policies)} (최종 판정 = "
          f"{'P' if 'P' in policies else policies[0]}) · 정답 {labels if labels else '없음 (판정만 출력)'}")
    print(s("━" * 80, "blue"))
    pipe = build_pipeline(cfg, factory, policies, plan)
    run_offline(cfg, clips, pipe, run_dir, labels, args.save_video or cfg.output.save_video)
    print(f"\n 결과 폴더  {run_dir}")
    print("   answers.csv            판정 결과 (labels.csv와 같은 형식: clip_id,type,answer,t_take)")
    print("   predictions_<실험군>.csv  실험군별 판정·경로·상위 판정 호출·처리 시간")
    if labels:
        print("   report.md              실험군 비교표 · 유형별 정확도 · 클립별 결과")


def cmd_cache_tracks(args, cfg: Config, plan: str, factory) -> None:
    if cfg.detector.backend == "cache":
        sys.exit("cache-tracks needs a real detector backend (ultralytics)")
    cfg.gate.enabled = False  # 모든 프레임 기록 → 노트북에서 게이트 on/off 둘 다 재생 가능
    pipe = TheftPipeline(cfg, None, ["B1"], record_tracks=True)
    for clip in collect_clips(args.clips):
        t0 = time.perf_counter()
        pipe.run_clip(clip)
        print(f"cached {clip.name} ({time.perf_counter() - t0:.1f}s) → {cfg.detector.cache_dir}", flush=True)


def cmd_sweep(args, cfg: Config, plan: str, factory) -> None:
    values = [v.strip() for v in args.values.split(",") if v.strip()]
    labels = _labels(args)
    if labels is None:
        sys.exit("sweep needs --labels")
    run_dir = make_run_dir(cfg.output.dir, plan, args.tag or f"sweep_{args.param}")
    policies = args.policies or cfg.cascade.policies
    clips = collect_clips(args.clips)

    base = build_pipeline(cfg, factory, policies, plan)  # 모델 1회 로드 후 재사용
    # 상위 판정 설정(heavy.*)을 바꾸는 sweep이면 값마다 상위 판정기를 새로 만든다 (YOLO는 재사용)
    rebuild_heavy = args.param.startswith("heavy.")
    rows = []
    for v in values:
        c = cfg.copy()
        c.set(f"{args.param}={v}")
        heavy = None if rebuild_heavy else base.heavy
        pipe = TheftPipeline(c, factory if rebuild_heavy else None, policies, heavy=heavy, tracker=base.tracker)
        sub = run_dir / f"{args.param}={v}"
        sub.mkdir(exist_ok=True)
        print(f"=== {args.param} = {v}", flush=True)
        evals = run_offline(c, clips, pipe, sub, labels, False, quiet=not args.verbose)
        for p, e in evals.items():
            o = e["overall"]
            row = {"param": args.param, "value": v, "policy": p, **{k: o.get(k) for k in (
                "score", "accuracy", "theft_recall", "unknown", "false_alarm", "miss", "wrong_time",
                "mean_abs_dt", "heavy_calls", "yolo_runs", "mean_ms_per_clip")}}
            for t, s in e["per_type"].items():
                row[f"acc_{t}"] = s.get("accuracy")
            rows.append(row)
            print(f"  {p:3s} score={o['score']} acc={o['accuracy']} heavy={o['heavy_calls']} "
                  f"yolo={o['yolo_runs']} ms/clip={o['mean_ms_per_clip']}", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("acc_"), k))
    with open(run_dir / "sweep.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    _plot_sweep(rows, run_dir / "sweep.png", args.param)
    print(f"→ {run_dir}")


def _plot_sweep(rows, out: Path, param: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib 없음 — 그래프 생략)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for p in sorted({r["policy"] for r in rows}):
        rs = [r for r in rows if r["policy"] == p]
        xs = [r["value"] for r in rs]
        axes[0].plot(xs, [r["score"] for r in rs], marker="o", label=p)
        axes[1].plot([r["heavy_calls"] for r in rs], [r["accuracy"] for r in rs], marker="o", label=p)
        for r in rs:
            axes[1].annotate(str(r["value"]), (r["heavy_calls"], r["accuracy"]), fontsize=8)
    axes[0].set_xlabel(param); axes[0].set_ylabel("score"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].set_xlabel("heavy calls"); axes[1].set_ylabel("accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def cmd_eval(args, cfg: Config, plan: str, factory) -> None:
    labels = load_labels(Path(args.labels))
    evals = {}
    for pred in args.pred:
        with open(pred, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        evals[rows[0]["policy"] if rows else Path(pred).stem] = evaluate(rows, labels, cfg.score)
    print(markdown_report(evals))


def cmd_bench_heavy(args, cfg: Config, plan: str, factory: Optional[HeavyFactory]) -> None:
    import numpy as np
    from .types import PersonCrop

    if factory is None:
        sys.exit("this plan has no heavy judge")
    heavy = factory(cfg)
    t0 = time.perf_counter()
    heavy.warmup()
    print(f"warmup {1e3 * (time.perf_counter() - t0):.0f} ms")
    rng = np.random.default_rng(0)

    def fake(i):
        img = rng.integers(0, 255, (cfg.crop.out_height, cfg.crop.out_height // 2, 3), dtype=np.uint8)
        return PersonCrop(i, 0.0, 0, img, None, (0, 0, 1, 1), False, False, False, 1.0)

    k = int(heavy.params.get("max_crops", 4))
    lat = []
    for i in range(args.n):
        t1 = time.perf_counter()
        heavy.compare([fake(1) for _ in range(k)], [fake(2) for _ in range(k)])
        lat.append((time.perf_counter() - t1) * 1e3)
    lat = np.array(lat)
    print(f"{heavy.name}: compare({k} vs {k} crops) n={args.n}  mean={lat.mean():.1f}ms  "
          f"p50={np.percentile(lat, 50):.1f}ms  p95={np.percentile(lat, 95):.1f}ms")


def _lock_camera(src, args) -> str:
    """웹캠의 자동 노출·자동 화이트밸런스를 끄고 보정값(camera.json)으로 고정한다.
    자동이면 사람이 들어올 때마다 화면 밝기·색이 바뀌어 S0(빈 화면 대비 변화)과 옷 색 비교가 흔들린다.
    UVC 카메라는 스트리밍 '중'에 넣은 값만 적용되므로 프레임을 몇 장 받은 뒤 설정한다 (datatools/record.py와 같은 방식)."""
    path = Path(args.cam_config)
    if not path.exists():
        print(f" [주의] {path} 없음 → 카메라 자동 노출 상태로 실행합니다. 먼저 ./theft calibrate 를 권장합니다")
        return " · 카메라 자동(보정 안 됨)"
    try:
        from datatools.record import apply_controls
    except ImportError as e:
        print(f" [주의] 카메라 제어 모듈을 불러오지 못함 ({e}) → 자동 노출 상태로 실행")
        return " · 카메라 자동"
    cam = json.loads(path.read_text(encoding="utf-8"))
    for _ in range(5):
        src.cap.grab()
    apply_controls(f"/dev/video{int(args.camera)}", cam)
    for _ in range(10):                       # 새 값이 반영될 때까지 버림
        src.cap.grab()
    return f" · 카메라 고정 WB {cam['wb']}K 노출 {cam['exp']} gain {cam['gain']}"


def cmd_live(args, cfg: Config, plan: str, factory) -> None:
    import cv2
    from .video import Frame, VideoSource
    from .viz import banner_spec, draw

    from .report import LivePrinter, clip_summary

    web = None
    if args.web:                              # 모델 준비(수십 초) 전에 포트부터 확인
        from .webview import WebView
        try:
            web = WebView(args.port)
        except OSError:
            raise SystemExit(f"포트 {args.port}을 이미 쓰는 중 — ./theft preview(구도 맞추기)나 다른 live를 먼저 끄세요 (Ctrl+C)")
    pipe = build_pipeline(cfg, factory, [args.policy], plan)
    src = VideoSource(int(args.camera) if str(args.camera).isdigit() else args.camera)
    cam_note = _lock_camera(src, args) if src.is_camera else ""
    if web is not None:
        cam_note += f" · 브라우저 http://192.168.55.1:{args.port}"
    # 시작 대기: 실행한 사람이 화면 밖으로 나갈 시간 (그 뒤 빈 화면 기준을 잡음). 파일 입력은 기본 0
    delay = args.start_delay if args.start_delay is not None else (5.0 if src.is_camera else 0.0)
    printer = LivePrinter()
    printer.header("LIVE", f"camera {args.camera} · {src.width}x{src.height} · policy {args.policy}{cam_note}"
                           f"{f' · {delay:.0f}초 뒤 시작' if delay > 0 else ''} · Ctrl+C로 종료")
    proc = pipe.new_processor("live", src.width, src.height, src.fps, on_event=printer, async_judge=True)
    writer = None
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (src.width, src.height))
    # 파일을 카메라 대신 넣을 때 --realtime: 원래 fps 속도로 재생 (웹캠과 같은 조건으로 데모 미리 보기)
    realtime = args.realtime and not src.is_camera
    ema, last = None, time.perf_counter()
    t_start, written = time.perf_counter(), 0
    last_frame, last_info, ended = None, None, False
    offset = None                             # 시작 대기 뒤 첫 프레임의 (index, t) — 감지는 여기서 0초로 시작
    try:
        for frame in src:
            if realtime:
                wait = t_start + frame.t - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            if frame.t < delay:               # 시작 대기: 감지 없이 화면만 보여 줌
                vis = draw(frame.image, None, countdown=delay - frame.t)
                if web is not None:
                    web.show(vis, dict(banner_spec(None, delay - frame.t), countdown=delay - frame.t))
                if args.show:
                    cv2.imshow("theft-detection", vis)
                    cv2.waitKey(1)
                continue
            if offset is None:
                offset = (frame.index, frame.t)
            frame = Frame(frame.index - offset[0], frame.t - offset[1], frame.image)
            info = proc.process(frame)
            now = time.perf_counter()
            inst = 1.0 / max(now - last, 1e-6)
            last = now
            ema = inst if ema is None else 0.9 * ema + 0.1 * inst
            vis = draw(frame.image, info, ema)
            if web is not None:
                web.show(vis, dict(banner_spec(info), t=info.t, fps=ema))
            last_frame, last_info = frame.image, info
            if writer is not None:
                # 녹화본을 실제 경과 시간에 맞춘다: 처리가 늦어 건너뛴 시간만큼 같은 화면을 채워 넣음
                # (처리 fps대로 저장하면 영상이 실제보다 빨리 재생됨 — 공지 p12의 VideoWriter 주의와 같은 문제)
                due = max(written + 1, int((now - t_start) * src.fps))
                while written < due:
                    writer.write(vis)
                    written += 1
            if args.show:
                cv2.imshow("theft-detection", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        ended = True
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
    results = proc.finalize()                 # 진행 중인 S3 판정을 마저 끝냄
    final_vis = None
    if ended and last_info is not None and proc.takes and not proc.takes[-1].cancelled:
        import dataclasses
        tk = proc.takes[-1]
        info = dataclasses.replace(last_info, outcome=tk.outcomes.get(args.policy), judging=False,
                                   t_take=tk.t_take, events=proc.event_log[-12:])
        final_vis = draw(last_frame, info, ema)
        if web is not None:
            web.show(final_vis, dict(banner_spec(info), t=info.t, fps=ema))
    if writer is not None:
        # 영상 파일이 판정 완료 전에 끝나면 결과가 녹화에 거의 안 남는다 → 마지막 화면에 최종 판정을 3초 붙임
        if final_vis is not None:
            for _ in range(int(3 * src.fps)):
                writer.write(final_vis)
        writer.release()
    cv2.destroyAllWindows()
    clip_summary(results)
    if web is not None:
        if ended:                             # 영상 파일이 끝나도 브라우저에 최종 판정을 띄워 둠
            print("영상 끝 — 브라우저에 최종 판정 표시 중 · Ctrl+C로 종료", flush=True)
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        web.close()


def _labels(args) -> Optional[Path]:
    p = getattr(args, "labels", None)
    return Path(p) if p else None


# ---------------------------------------------------------------------- entry
def build_parser(plan: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"python -m {plan}.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="config yaml (기본: 안 폴더의 config.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL", help="설정 덮어쓰기, 예: fsm.debounce_sec=2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def clip_args(p, labels=True):
        p.add_argument("clips", nargs="+", help="영상 파일 / 폴더 / glob")
        if labels:
            p.add_argument("--labels", help="labels.csv")
        p.add_argument("--policies", nargs="+", choices=["B1", "P", "B3", "B2"])
        p.add_argument("--tag", help="출력 폴더 이름")

    p = sub.add_parser("offline"); clip_args(p)
    p.add_argument("--save-video", action="store_true", help="디버그 오버레이 영상 저장")
    p = sub.add_parser("cache-tracks"); p.add_argument("clips", nargs="+")
    p = sub.add_parser("sweep"); clip_args(p)
    p.add_argument("--param", required=True, help="예: fsm.debounce_sec")
    p.add_argument("--values", required=True, help="예: 0.5,1,2,3")
    p.add_argument("--verbose", action="store_true")
    p = sub.add_parser("eval"); p.add_argument("--pred", nargs="+", required=True); p.add_argument("--labels", required=True)
    p = sub.add_parser("bench-heavy"); p.add_argument("-n", type=int, default=20)
    p = sub.add_parser("live")
    p.add_argument("--camera", default="0", help="카메라 번호 또는 영상 파일 (파일이면 --realtime 권장)")
    p.add_argument("--realtime", action="store_true", help="영상 파일을 원래 fps 속도로 재생 (웹캠처럼)")
    p.add_argument("--policy", default="P", choices=["B1", "P", "B3"])
    p.add_argument("--show", action="store_true", help="Jetson에 연결된 모니터에 창으로 표시")
    p.add_argument("--web", action="store_true", help="노트북 브라우저로 표시: http://192.168.55.1:8765")
    p.add_argument("--port", type=int, default=8765, help="--web 포트 (기본 8765)")
    p.add_argument("--start-delay", type=float, default=None,
                   help="시작 대기 초 — 실행한 사람이 화면 밖으로 나갈 시간 (기본: 카메라 5초, 파일 0초)")
    p.add_argument("--record", help="오버레이 영상 저장 경로 (.mp4)")
    p.add_argument("--cam-config", default="cam/camera.json",
                   help="웹캠 고정값(WB·노출·gain) 파일 — ./theft calibrate 로 생성 (기본: cam/camera.json)")
    # --set/--config 는 명령 뒤에도 쓸 수 있게 (./theft run <폴더> --set a.b=c 처럼 실행기가 명령을 앞에 붙이므로)
    for p in sub.choices.values():
        p.add_argument("--set", dest="set_sub", action="append", default=[], metavar="KEY=VAL", help="설정 덮어쓰기")
        p.add_argument("--config", dest="config_sub", help="config yaml")
    return ap


COMMANDS = {"offline": cmd_offline, "cache-tracks": cmd_cache_tracks, "sweep": cmd_sweep, "eval": cmd_eval,
            "bench-heavy": cmd_bench_heavy, "live": cmd_live}


def main(plan_name: str, heavy_factory: Optional[HeavyFactory], default_config: Path,
         argv: Optional[List[str]] = None) -> None:
    import os
    import warnings
    os.environ.setdefault("YOLO_VERBOSE", "False")        # ultralytics 진행 로그 끄기
    warnings.filterwarnings("ignore", message=".*Axes3D.*")  # Jetson의 matplotlib 중복 설치 경고
    args = build_parser(plan_name).parse_args(argv)
    config = args.config_sub or args.config
    cfg = Config.load(Path(config) if config else default_config, args.set + args.set_sub)
    COMMANDS[args.cmd](args, cfg, plan_name, heavy_factory)
