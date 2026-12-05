"""연속 녹화 세션 (Jetson에서 실행) — 공지 11~12쪽 절차를 따르되, 이 보드·웹캠에서 실측한 문제를 반영했다.

실측 사항 (Logitech C270, Jetson, v4l2-ctl 없음)
  - 스트리밍 시작 '전'에 넣은 제어값(노출·gain 등)은 스트림이 시작되면 무시된다 → 녹화 중에 넣어야 한다
  - fps 자동 저하(exposure_dynamic_framerate)가 기본 1(켜짐) → 0으로 꺼야 한다 (공지 '필수')
  - 노출은 333(=1/30초)을 넘으면 30fps 유지 불가, C270 노출은 계단식 → 밝기는 gain으로 맞춘다

절차
  1) 보정(--calibrate, 장소·조명마다 1회): 스트리밍 중 노출 333 고정 → 밝은 영역이 날아가지 않는 범위에서 gain 선택
     → 흰 종이(무채색)가 가장 중립이 되는 WB 선택 → <out>/camera.json 저장
  2) 녹화: ffmpeg -c:v copy (녹화 중 인코딩 없음) 시작 → 스트리밍 중 제어값 적용 → H.264 변환 시 앞쪽 워밍업 구간을 잘라
     정확히 N초 → 프레임 수 검사 → 파일명 cNNN_<유형>_<태그>.mp4, labels.csv 한 줄 추가 (t_take는 autolabel이 채움)

    python -m datatools.record --out clips --calibrate   # 흰 종이를 화면에 두고 1회
    python -m datatools.record --out clips --snapshot    # 구도·색 확인 (1장)
    python -m datatools.record --out clips --preview     # 구도 맞추기: 노트북 브라우저로 실시간 화면
    python -m datatools.record --out clips               # 녹화 세션 (유형만 입력, 미리보기 함께 켜짐)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from .preview import PORT, CameraFeed, FrameHub, IdlePreview, serve
from .labels import DEFAULT_DIFF, TYPES, answer_of, next_clip_id, read_labels, write_labels
from .v4l2ctl import V4L2Device

FPS = 30
SIZE = "1280x720"
MAX_EXP_30FPS = 333          # 노출 단위 100µs → 33.3ms = 1/30s (공지 11쪽: 30fps면 333 이하)
WARMUP_SEC = 1.5             # 녹화 앞부분 — 제어값이 적용되기 전 프레임, 변환 때 잘라낸다
DEFAULT_CAM = {"wb": 4500, "exp": 200, "gain": 16}   # 공지 cam_setup.sh 기본값 (보정 전)


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg가 없습니다: sudo apt install ffmpeg  또는  pip install imageio-ffmpeg")


# ---------------------------------------------------------------------- camera controls
def apply_controls(device: str, cam: Dict, verbose: bool = False) -> None:
    """공지 cam_setup.sh 순서: 자동 끄기 → 값 설정. 반드시 스트리밍 중에 호출한다."""
    steps = [("exposure_dynamic_framerate", 0), ("white_balance_automatic", 0),
             ("white_balance_temperature", int(cam["wb"])), ("auto_exposure", 1),
             ("exposure_time_absolute", int(cam["exp"])), ("gain", int(cam["gain"]))]
    with V4L2Device(device) as d:
        for name, val in steps:
            ok = d.set(name, val)
            if verbose:
                print(f"  {name:28s} = {val:<6} {'ok' if ok else '(실패)'}")


def _open_stream(device: str) -> cv2.VideoCapture:
    idx = int(device.replace("/dev/video", "")) if device.startswith("/dev/video") else int(device)
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    if not cap.isOpened():
        sys.exit(f"카메라를 열 수 없습니다: {device}")
    for _ in range(5):  # 스트리밍 시작
        cap.grab()
    return cap


def _frame(cap: cv2.VideoCapture, settle: int = 12) -> np.ndarray:
    for _ in range(settle):  # 제어값 변경이 반영될 때까지 버림
        cap.grab()
    ok, fr = cap.read()
    if not ok:
        sys.exit("카메라 프레임을 읽지 못했습니다")
    return fr


def _stats(fr: np.ndarray) -> Dict[str, float]:
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    return {"median": float(np.median(g)), "sat": float((g >= 250).mean() * 100), "dark": float((g <= 15).mean() * 100)}


def _neutral_error(fr: np.ndarray) -> float:
    """밝지만 포화되지 않은 상위 5% 픽셀(흰 종이·벽)의 색 치우침. 0 = 완전 중립."""
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    ok = (g < 245) & (fr.max(axis=2) < 250)       # 포화된 픽셀(색 정보 없음)은 제외하고
    if ok.sum() < 2000:
        return 9.9
    lo = np.percentile(g[ok], 95)                 # 남은 픽셀 중 가장 밝은 5%
    sel = ok & (g >= lo) & (g >= 60)
    if sel.sum() < 500:
        return 9.9
    b, gr, r = fr[sel].reshape(-1, 3).mean(0)
    return float(max(abs(b - gr), abs(r - gr)) / max(gr, 1.0))


def calibrate(device: str, goal: float = 100.0, start_wb: int = 5000) -> Dict:
    """장소·조명마다 1회. 화면에 흰 종이를 두면 WB 선택이 정확해진다 (공지: 흰 종이가 희게)."""
    cap = _open_stream(device)
    cam = {"wb": start_wb, "exp": MAX_EXP_30FPS, "gain": 0}
    apply_controls(device, cam)
    base_sat = _stats(_frame(cap))["sat"]  # 조명·창문처럼 원래 포화된 영역

    print(f"gain 탐색 (노출 {MAX_EXP_30FPS} 고정, 목표 밝기 중앙값 {goal:.0f}):")
    chosen, st = 0, _stats(_frame(cap))
    for g in (0, 16, 32, 48, 64, 96, 128, 160, 192, 224, 255):
        cam["gain"] = g
        apply_controls(device, cam)
        s = _stats(_frame(cap))
        print(f"  gain={g:3d}  밝기={s['median']:5.1f}  포화={s['sat']:5.2f}%")
        if s["sat"] - base_sat > 2.0:   # 밝은 영역이 날아가기 시작 → 직전 gain
            break
        chosen, st = g, s
        if s["median"] >= goal:
            break
    cam["gain"] = chosen

    print("WB 탐색 (흰색이 가장 중립인 값):")
    best = (9.9, start_wb)
    for wb in range(2800, 6600, 300):
        cam["wb"] = wb
        apply_controls(device, cam)
        err = _neutral_error(_frame(cap))
        print(f"  WB={wb}K  치우침={err:.3f}")
        best = min(best, (err, wb))
    if best[0] >= 9.9:  # 측정 불가 (밝은 무채색 영역 없음) → 기본값 유지
        print(f"  흰색 기준 영역을 찾지 못함 → WB {start_wb}K 유지 (흰 종이를 화면에 두고 다시 보정 권장)")
        best = (9.9, start_wb)
    cam["wb"] = best[1]
    apply_controls(device, cam)
    st = _stats(_frame(cap))
    t0, n = time.time(), 0
    while time.time() - t0 < 2.0:
        cap.grab()
        n += 1
    fps = n / (time.time() - t0)
    cap.release()

    cam.update({"brightness": round(st["median"], 1), "dark_pct": round(st["dark"], 1), "neutral_error": round(best[0], 3),
                "fps": round(fps, 1), "calibrated_at": time.strftime("%Y-%m-%d %H:%M")})
    print(f"→ WB={cam['wb']}K  exposure={cam['exp']}  gain={cam['gain']}  밝기 {st['median']:.0f}  "
          f"색 치우침 {best[0]:.3f}  실측 {fps:.1f} fps")
    if st["median"] < 0.6 * goal:
        print(f"[조명 부족] 30fps를 지키는 노출에서 밝기 {st['median']:.0f} (목표 {goal:.0f}). 조명을 밝히거나 밝은 장소에서 "
              "촬영하세요 — 어두우면 노이즈가 커지고 옷 색 판정이 흔들립니다.")
    if best[0] > 0.15:
        print("[주의] 흰색이 중립이 되지 않음 — 화면에 흰 종이를 두고 다시 보정하거나 조명 색을 확인하세요.")
    if fps < 28:
        print(f"[경고] 실측 {fps:.1f} fps — 30fps 미달 (USB 연결/대역폭 확인)")
    return cam


def snapshot(device: str, cam: Dict, out: Path) -> None:
    """보정값을 적용한 상태의 1장 (공지 12쪽: 앞 프레임 버리고 저장) — 구도·색 확인용."""
    cap = _open_stream(device)
    apply_controls(device, cam)
    fr = _frame(cap, 30)
    cap.release()
    ok, buf = cv2.imencode(".jpg", fr)
    out.write_bytes(buf.tobytes())
    s = _stats(fr)
    print(f"snapshot → {out}  (밝기 {s['median']:.0f}, 포화 {s['sat']:.1f}%, 거의 검정 {s['dark']:.0f}%)")


# ---------------------------------------------------------------------- record
def count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def _signals(seconds: float) -> None:
    """녹화 진행 신호만 준다 (클립 시간 기준). 언제 등장·퇴장할지는 지시하지 않는다 —
    실제 상황처럼 사람은 아무 때나 불쑥 나타날 수 있고, 시스템도 그것을 전제로 설계되어 있다."""
    def run():
        time.sleep(WARMUP_SEC)
        print("\a● 녹화 시작", flush=True)
        if seconds > 12:
            time.sleep(seconds - 10)
            print("\a● 종료 10초 전", flush=True)
    threading.Thread(target=run, daemon=True).start()


def record_clip(ff: str, device: str, cam: Dict, out_dir: Path, name: str, seconds: int,
                hub: Optional[FrameHub] = None) -> Optional[Path]:
    """hub가 있으면 같은 ffmpeg가 미리보기도 내보낸다 (녹화는 -c:v copy 그대로)."""
    mkv, mp4 = out_dir / f"{name}.mkv", out_dir / f"{name}.mp4"
    total = seconds + WARMUP_SEC + 0.5
    feed = CameraFeed(ff, device, SIZE, FPS, hub=hub, record_to=mkv, seconds=total)
    if hub is not None:
        hub.set_status(state="rec", clip=name, sec=seconds, t0=time.time() + WARMUP_SEC)
    # 스트리밍이 시작된 뒤에 제어값을 넣는다 (시작 전 값은 무시됨 — 실측). 두 번 넣어 확실히 적용
    for delay in (0.3, 0.7):
        time.sleep(delay)
        apply_controls(device, cam)
    _signals(seconds)
    rc = feed.wait()
    if hub is not None:
        hub.set_status(state="convert", clip=name)
    if rc != 0 or not mkv.exists():
        print("[실패] 녹화 오류 — 카메라 연결/장치 이름을 확인하세요")
        return None
    print("  변환 중 (워밍업 제거, H.264 crf 20)...", flush=True)
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mkv), "-ss", f"{WARMUP_SEC:.2f}", "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
                    str(mp4)], check=True)
    mkv.unlink(missing_ok=True)
    n = count_frames(mp4)
    expect = seconds * FPS
    if n < expect * 0.97:
        print(f"  [경고] 프레임 {n} / 기대 {expect} — 누락. 노출(≤333)·조명·USB 확인 후 재녹화 권장")
        bad = mp4.with_name(mp4.stem + "_DROPPED.mp4")
        mp4.rename(bad)
        return bad
    print(f"  프레임 수 {n} / 기대 {expect}  OK")
    return mp4


# ---------------------------------------------------------------------- session
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="clips")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--sec", type=int, default=40)
    ap.add_argument("--tag", default="on", help="파일명 마지막 부분 (공지 예: c001_T1_on)")
    ap.add_argument("--calibrate", action="store_true", help="gain·WB 자동 보정 → <out>/camera.json + 스냅샷")
    ap.add_argument("--snapshot", action="store_true", help="현재 설정으로 snap.jpg만 저장")
    ap.add_argument("--wb", type=int, help="덮어쓰기 (기본: camera.json)")
    ap.add_argument("--exp", type=int, help="덮어쓰기 (기본: camera.json)")
    ap.add_argument("--gain", type=int, help="덮어쓰기 (기본: camera.json)")
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--preview", action="store_true", help="녹화 없이 실시간 미리보기만 (구도 맞추기)")
    ap.add_argument("--no-preview", action="store_true", help="녹화 세션에서 미리보기 끄기")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_exe()
    if not Path(args.device).exists():
        sys.exit(f"카메라 장치 없음: {args.device} (USB 웹캠 연결 확인: ls /dev/video*)")

    cam_file = out / "camera.json"
    if args.calibrate:
        cam = calibrate(args.device)
        cam_file.write_text(json.dumps(cam, indent=1), encoding="utf-8")
        print(f"저장: {cam_file} — 이후 녹화가 이 값을 사용합니다")
        snapshot(args.device, cam, out / "snap.jpg")
        return
    cam = dict(DEFAULT_CAM)
    if cam_file.exists():
        cam.update(json.loads(cam_file.read_text(encoding="utf-8")))
    else:
        print("[주의] camera.json 없음 → 공지 기본값 사용. 먼저 --calibrate 를 권장합니다")
    for k in ("wb", "exp", "gain"):
        if getattr(args, k) is not None:
            cam[k] = getattr(args, k)
    if cam["exp"] > MAX_EXP_30FPS:
        print(f"[경고] exposure {cam['exp']} > {MAX_EXP_30FPS} → 30fps 유지 불가")
    print(f"카메라 설정: WB={cam['wb']}K exposure={cam['exp']} gain={cam['gain']} (fps 자동 저하 끔)")
    if args.snapshot:
        snapshot(args.device, cam, out / "snap.jpg")
        return

    hub: Optional[FrameHub] = None
    idle: Optional[IdlePreview] = None
    if args.preview or not args.no_preview:
        hub = FrameHub()
        try:
            serve(hub, args.port)
        except OSError as e:
            sys.exit(f"미리보기 서버를 열 수 없습니다 (포트 {args.port}): {e} — 이전 세션이 남아 있으면 종료하세요")
        idle = IdlePreview(ff, args.device, SIZE, FPS, hub, lambda: apply_controls(args.device, cam))
        idle.start()
        print(f"\n미리보기: 노트북 브라우저에서  http://192.168.55.1:{args.port}  (녹화 중에도 계속 보임)")
    if args.preview:
        try:
            input("구도를 맞춘 뒤 Enter = 종료 > ")
        except (KeyboardInterrupt, EOFError):
            pass
        idle.stop()
        return
    try:
        _session(args, ff, cam, out, hub, idle)
    finally:
        if idle is not None:
            idle.stop()


def _session(args, ff: str, cam: Dict, out: Path, hub: Optional[FrameHub], idle: Optional[IdlePreview]) -> None:
    labels_path = out / "labels.csv"
    labels = read_labels(labels_path)
    print(f"\n유형: {' '.join(TYPES)}   (q = 종료)")
    while True:
        labels = read_labels(labels_path)
        existing = list(labels) + [p.stem.split('_')[0] for p in out.glob("c*_*.mp4")]
        cid = next_clip_id(existing)
        t = input(f"\n[{cid}] 유형 입력 > ").strip().upper()
        if t in ("Q", "QUIT", ""):
            break
        if t[:2] not in TYPES:
            print(f"  알 수 없는 유형: {t}")
            continue
        diff = "-"
        if t.startswith("T"):
            d = input(f"  차이(diff) [Enter = {DEFAULT_DIFF[t[:2]]}] > ").strip()
            diff = d or DEFAULT_DIFF[t[:2]]
        name = f"{cid}_{t}_{args.tag}"
        for i in range(args.countdown, 0, -1):
            print(f"  {i}초 후 녹화 시작", flush=True)
            time.sleep(1)
        if idle is not None:
            idle.stop()                     # 카메라는 한 프로세스만 열 수 있음 → 녹화 ffmpeg로 넘김
        try:
            mp4 = record_clip(ff, args.device, cam, out, name, args.sec, hub)
        finally:
            if hub is not None:
                hub.set_status(state="idle")
            if idle is not None:
                idle.start()
        if mp4 is None:
            continue
        if mp4.stem.endswith("_DROPPED"):
            print("  프레임 누락 클립은 라벨에 넣지 않습니다 — 같은 번호로 다시 녹화하세요")
            continue
        labels = read_labels(labels_path)  # 다른 도구(autolabel)가 그사이 쓴 값을 덮어쓰지 않도록 다시 읽고 이 줄만 갱신
        labels[cid] = {"clip_id": cid, "type": t, "answer": answer_of(t), "t_take": "", "diff": diff}
        write_labels(labels_path, labels)
        print(f"  저장: {mp4.name}  (t_take는 녹화 후 autolabel이 채움)")
        again = input("  다시 찍기 = r, 계속 = Enter > ").strip().lower()
        if again == "r":
            mp4.unlink(missing_ok=True)
            labels = read_labels(labels_path)
            labels.pop(cid, None)
            write_labels(labels_path, labels)
            print(f"  {name} 삭제 — 같은 번호로 다시 녹화합니다")

    n_t = sum(1 for r in labels.values() if r["answer"] == "THEFT")
    print(f"\n세션 종료: 총 {len(labels)}개 (THEFT {n_t}, OWNER {len(labels) - n_t})")
    print(f"다음: python -m datatools.autolabel {out}   (t_take 자동 기입 + 확인 이미지)")


if __name__ == "__main__":
    main()
