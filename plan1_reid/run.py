"""1안 실행 진입점 — 프로젝트 루트에서:  python -m plan1_reid.run <command> ...  (--help 참고)"""
from pathlib import Path

from theft_core.cli import main

from .reid_judge import build_heavy

if __name__ == "__main__":
    main("plan1_reid", build_heavy, Path(__file__).with_name("config.yaml"))
