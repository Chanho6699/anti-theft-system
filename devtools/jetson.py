"""노트북(코드 편집) ↔ Jetson(GPU 실행) 개발 브리지. 노트북에서 실행한다.

  python devtools/jetson.py setup-key             # SSH 키 생성 + Jetson 등록 명령 안내 (최초 1회)
  python devtools/jetson.py check                 # 접속/환경(JetPack·CUDA·torch·ultralytics) 확인
  python devtools/jetson.py sync [--data]         # 코드(+영상) 전송
  python devtools/jetson.py run plan1_reid offline inputs --tag t1   # 전송 → Jetson 실행 → 결과 회수
  python devtools/jetson.py exec "nvidia-smi"     # Jetson 작업 폴더에서 임의 명령
  python devtools/jetson.py pull                  # outputs/, cache/tracks/ 회수
  python devtools/jetson.py deploy plan1_reid     # 채택안만 deploy_dir 에 독립 설치 (최종)

rsync가 없는 Windows에서도 동작하도록 ssh + tar 스트림만 사용한다.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = Path(__file__).with_name("jetson.yaml")
EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", "outputs", "cache"}
EXCLUDE_SUFFIX = {".pyc", ".engine", ".mkv"}

# ~/.local 의 다른 실습 패키지(numpy 1.x용 빌드 등)가 venv를 가리지 않도록 user site 비활성화
PY_ENV = "PYTHONNOUSERSITE=1"


def load_cfg() -> Dict:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    if cfg.get("user") in (None, "", "CHANGE_ME"):
        sys.exit("devtools/jetson.yaml 의 user 를 Jetson 아이디로 바꿔 주세요.")
    return cfg


def target(cfg) -> str:
    return f"{cfg['user']}@{cfg['host']}"


def ssh_base(cfg, batch: bool = True, tty: bool = False) -> List[str]:
    cmd = ["ssh", "-p", str(cfg.get("port", 22)), "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=30"]
    if batch:
        cmd += ["-o", "BatchMode=yes"]
    if tty:
        cmd += ["-t"]  # Ctrl+C가 원격 프로세스까지 전달되도록
    return cmd + [target(cfg)]


def remote_write(cfg, path: str, content: str, mode: str = "644") -> None:
    res = subprocess.run(ssh_base(cfg) + [f'cat > "{path}" && chmod {mode} "{path}"'],
                         input=content.encode("utf-8"))
    if res.returncode != 0:
        sys.exit(f"[jetson] failed to write {path}")


def remote(cfg, command: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    full = ssh_base(cfg) + [command]
    res = subprocess.run(full, capture_output=capture, text=capture, encoding="utf-8" if capture else None)
    if check and res.returncode != 0:
        msg = res.stderr if capture else ""
        sys.exit(f"[jetson] remote command failed ({res.returncode}): {command}\n{msg}")
    return res


def rdir(path: str) -> str:
    """원격 경로: '~/x' → '$HOME/x' (따옴표 안에서도 확장되도록)."""
    return path.replace("~", "$HOME", 1) if path.startswith("~") else path


# ---------------------------------------------------------------------- file transfer
def iter_files(paths: Iterable[str]) -> Iterable[Path]:
    for p in paths:
        src = ROOT / p
        if src.is_file():
            yield src
        elif src.is_dir():
            for dirpath, dirnames, filenames in os.walk(src):
                dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
                for fn in filenames:
                    f = Path(dirpath) / fn
                    if f.suffix not in EXCLUDE_SUFFIX:
                        yield f


def push(cfg, files: List[Path], dest: str) -> None:
    if not files:
        return
    cmd = ssh_base(cfg) + [f'mkdir -p "{rdir(dest)}" && tar xzmf - -C "{rdir(dest)}"']  # m: Jetson 시계가 어긋나도 경고 없이 현재 시각으로
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdin, mode="w|gz") as tar:
        for f in files:
            tar.add(str(f), arcname=f.relative_to(ROOT).as_posix())
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("[jetson] push failed")


def remote_sizes(cfg, dest: str, rel_paths: List[str]) -> Dict[str, int]:
    if not rel_paths:
        return {}
    quoted = " ".join(shlex.quote(p) for p in rel_paths)
    res = remote(cfg, f'cd "{rdir(dest)}" 2>/dev/null && find {quoted} -type f -printf "%s %p\\n" 2>/dev/null; true',
                 check=False, capture=True)
    out = {}
    for line in (res.stdout or "").splitlines():
        size, _, path = line.partition(" ")
        if size.isdigit():
            out[path.strip()] = int(size)
    return out


def cmd_sync(cfg, data: bool = False, dest: str = None) -> None:
    dest = dest or cfg["remote_dir"]
    code = list(iter_files(cfg["code"]))
    push(cfg, code, dest)
    print(f"[jetson] synced {len(code)} code files → {dest}")
    if data:
        files = list(iter_files(cfg["data"]))
        rel = [f.relative_to(ROOT).as_posix() for f in files]
        existing = remote_sizes(cfg, dest, [p for p in cfg["data"] if (ROOT / p).exists()])
        todo = [f for f, r in zip(files, rel) if existing.get(r) != f.stat().st_size]
        push(cfg, todo, dest)
        print(f"[jetson] data: {len(todo)} uploaded, {len(files) - len(todo)} unchanged")


def cmd_pull(cfg, what: List[str] = None) -> None:
    what = what or cfg["pull"]
    dest = rdir(cfg["remote_dir"])
    existing = " ".join(shlex.quote(w) for w in what)
    cmd = ssh_base(cfg) + [f'cd "{dest}" && tar czf - $(ls -d {existing} 2>/dev/null)']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = 0
    with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tar:
        for m in tar:
            if not (m.isfile() or m.isdir()):
                continue
            target_path = (ROOT / m.name).resolve()
            if ROOT not in target_path.parents and target_path != ROOT:
                continue  # 경로 이탈 방지
            if hasattr(tarfile, "data_filter"):
                tar.extract(m, ROOT, filter="data")
            else:
                tar.extract(m, ROOT)
            n += m.isfile()
    proc.wait()
    print(f"[jetson] pulled {n} files ({', '.join(what)})")


def cmd_run(cfg, plan: str, args: List[str], no_sync: bool) -> None:
    run_module(cfg, f"{plan}.run", args, no_sync, cfg["pull"])


def run_module(cfg, module: str, args: List[str], no_sync: bool, pull: List[str]) -> None:
    """코드 전송 → Jetson에서 `python -m <module> args` (터미널이면 대화형) → 결과 회수."""
    if not no_sync:
        cmd_sync(cfg)
    quoted = " ".join(shlex.quote(a) for a in args)
    command = f'cd "{rdir(cfg["remote_dir"])}" && {PY_ENV} {cfg["python"]} -u -m {module} {quoted}'
    print(f"[jetson] $ {command}", flush=True)
    if module == "datatools.record" and not ({"--calibrate", "--snapshot", "--no-preview"} & set(args)):
        _open_preview_later(cfg)
    rc = subprocess.run(ssh_base(cfg, tty=sys.stdin.isatty()) + [command]).returncode
    if pull:
        cmd_pull(cfg, pull)
    if rc != 0:
        sys.exit(rc)


def _open_preview_later(cfg, port: int = 8765, delay: float = 4.0) -> None:
    """녹화 도구의 미리보기 서버가 뜰 즈음 노트북 브라우저를 연다 (USB 링크 주소)."""
    import threading
    import webbrowser
    url = f"http://{cfg['host']}:{port}"
    threading.Timer(delay, lambda: webbrowser.open(url)).start()


def cmd_exec(cfg, command: str) -> None:
    sys.exit(subprocess.run(ssh_base(cfg) + [f'cd "{rdir(cfg["remote_dir"])}" 2>/dev/null; {command}']).returncode)


def cmd_check(cfg) -> None:
    py = f'{PY_ENV} {cfg["python"]}'
    script = (
        "echo '--- host'; hostname; cat /etc/nv_tegra_release 2>/dev/null | head -1; "
        "dpkg -l 2>/dev/null | grep -E 'nvidia-jetpack ' | awk '{print \"jetpack\", $3}'; "
        "echo '--- disk/mem'; df -h ~ | tail -1; free -h | head -2; "
        f"echo '--- python'; {py} --version; "
        f"{py} -c \"import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())\" 2>&1 | tail -1; "
        f"{py} -c \"import ultralytics;print('ultralytics',ultralytics.__version__)\" 2>&1 | tail -1; "
        f"{py} -c \"import tensorrt;print('tensorrt',tensorrt.__version__)\" 2>&1 | tail -1; "
        f"{py} -c \"import onnxruntime as o;print('onnxruntime',o.__version__,o.get_available_providers())\" 2>&1 | tail -1; "
        f"{py} -c \"import cv2;print('opencv',cv2.__version__)\" 2>&1 | tail -1; "
        "echo '--- tools'; command -v trtexec || ls /usr/src/tensorrt/bin/trtexec 2>/dev/null; "
        "printf 'vlm server :8090 '; curl -s -m 2 http://127.0.0.1:8090/health || printf 'not running'; echo; "
        f"echo '--- models'; ls {rdir(cfg['remote_dir'])}/models 2>/dev/null | tr '\n' ' '; echo; "
        "echo '--- camera'; ls /dev/video* 2>/dev/null")
    remote(cfg, script, check=False)


def cmd_setup_key(cfg) -> None:
    key = Path.home() / ".ssh" / "id_ed25519"
    if not key.exists():
        key.parent.mkdir(exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key), "-C", "theft-dev"], check=True)
        print(f"created {key}")
    pub = key.with_suffix(".pub")
    print("\n아래 명령을 터미널에서 한 번 실행하고 Jetson 비밀번호를 입력하세요 (이후 비밀번호 없이 접속):\n")
    print(f'  type "{pub}" | ssh -p {cfg.get("port", 22)} {target(cfg)} '
          f'"mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"')
    print("\n(Git Bash라면 type 대신 cat)")


def cmd_deploy(cfg, plan: str) -> None:
    """채택안만 독립 설치: theft_core + <plan> + datatools + 실행기(theft) + models. 노트북 의존 없음."""
    dest = cfg["deploy_dir"]
    files = list(iter_files(["theft_core", plan, "datatools", "theft", "setup_jetson.sh", "requirements-jetson.txt", "README.md", "docs",
                             "submission/README.md", "submission/mapping.csv", "submission/clips/labels.csv"]))
    push(cfg, files, dest)
    d, dev = rdir(dest), rdir(cfg["remote_dir"])
    # 모델 파일(.engine 등)은 Jetson에서 빌드되므로 개발 폴더에서 복사. 실행기에 채택안을 기록하고 실행 권한 부여
    set_plan = f"s/^PLAN=.*/PLAN=\"${{THEFT_PLAN:-{plan}}}\"/"
    remote(cfg, f'mkdir -p "{d}/models" && (cp -rn "{dev}/models/." "{d}/models/" 2>/dev/null || true) && '
                f"sed -i '{set_plan}' \"{d}/theft\" && chmod 755 \"{d}/theft\" \"{d}/setup_jetson.sh\"")
    print(f"[jetson] deployed {plan} → {dest}\n"
          f"  Jetson에서:  cd {dest} && ./theft     (사용법)\n"
          f"               ./theft check · ./theft run <영상 또는 폴더> · ./theft live --show")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup-key")
    sub.add_parser("check")
    p = sub.add_parser("sync"); p.add_argument("--data", action="store_true")
    p = sub.add_parser("pull"); p.add_argument("what", nargs="*")
    p = sub.add_parser("run"); p.add_argument("plan", choices=["plan1_reid", "plan2_vlm"])
    p.add_argument("--no-sync", action="store_true"); p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("py", help="임의 모듈 실행: py datatools.record --out clips")
    p.add_argument("module"); p.add_argument("--no-sync", action="store_true")
    p.add_argument("--pull", default="", help="실행 후 회수할 경로(쉼표 구분), 예: clips,outputs")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("exec"); p.add_argument("command")
    p = sub.add_parser("deploy"); p.add_argument("plan", choices=["plan1_reid", "plan2_vlm"])
    a = ap.parse_args()

    cfg = load_cfg()
    if a.cmd == "setup-key":
        cmd_setup_key(cfg)
    elif a.cmd == "check":
        cmd_check(cfg)
    elif a.cmd == "sync":
        cmd_sync(cfg, a.data)
    elif a.cmd == "pull":
        cmd_pull(cfg, a.what)
    elif a.cmd == "run":
        cmd_run(cfg, a.plan, a.args, a.no_sync)
    elif a.cmd == "py":
        run_module(cfg, a.module, a.args, a.no_sync, [p for p in a.pull.split(",") if p])
    elif a.cmd == "exec":
        cmd_exec(cfg, a.command)
    elif a.cmd == "deploy":
        cmd_deploy(cfg, a.plan)


if __name__ == "__main__":
    main()
