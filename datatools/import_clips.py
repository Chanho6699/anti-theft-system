"""별도 제출한 영상을 채점 위치(submission/clips/)로 옮기고 규격을 검사한다.

    ./theft dataset <폴더 또는 .zip>          # 예: ./theft dataset /media/$USER/USB/clips
    ./theft dataset 다운로드.zip --to 다른/폴더

- 폴더면 하위 폴더까지, zip이면 압축 안에서 파일명 규칙(cNNN_<유형>_<태그>.mp4)에 맞는 영상만 복사한다.
- labels.csv는 저장소에 들어 있는 것을 그대로 쓴다. 가져온 쪽 labels.csv가 다르면 알려만 준다.
- 복사가 끝나면 datatools.validate 로 영상-라벨 대응 · 해상도 · fps · 프레임 수를 검사한다.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

from .labels import parse_name, read_labels


def _is_clip(name: str) -> bool:
    p = PurePosixPath(name.replace("\\", "/"))
    return p.suffix.lower() == ".mp4" and parse_name(p.stem) is not None and not p.name.startswith("._")


def _copy_from_dir(src: Path, dest: Path) -> list:
    done = []
    for p in sorted(src.rglob("*.mp4")):
        if not _is_clip(p.name) or p.resolve().parent == dest.resolve():
            continue
        out = dest / p.name
        if out.exists() and out.stat().st_size == p.stat().st_size:
            done.append((p.name, "이미 있음"))
            continue
        shutil.copy2(p, out)
        done.append((p.name, "복사"))
    return done


def _copy_from_zip(src: Path, dest: Path) -> list:
    done = []
    with zipfile.ZipFile(src) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if info.is_dir() or not _is_clip(info.filename):
                continue
            name = PurePosixPath(info.filename.replace("\\", "/")).name
            out = dest / name
            if out.exists() and out.stat().st_size == info.file_size:
                done.append((name, "이미 있음"))
                continue
            with z.open(info) as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
            done.append((name, "압축 풀기"))
    return done


def _labels_in_source(src: Path):
    if src.is_dir():
        found = sorted(src.rglob("labels.csv"))
        return found[0].read_text(encoding="utf-8-sig") if found else None
    with zipfile.ZipFile(src) as z:
        for n in z.namelist():
            if PurePosixPath(n.replace("\\", "/")).name == "labels.csv":
                return z.read(n).decode("utf-8-sig")
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="./theft dataset", description="제출 영상을 submission/clips/로 옮기고 검사")
    ap.add_argument("source", help="영상이 들어 있는 폴더 또는 .zip")
    ap.add_argument("--to", default="submission/clips", help="옮길 위치 (기본: submission/clips)")
    args = ap.parse_args(argv)
    src, dest = Path(args.source).expanduser(), Path(args.to)
    if not src.exists():
        sys.exit(f"없는 경로입니다: {src}")
    dest.mkdir(parents=True, exist_ok=True)

    if src.is_dir() and src.resolve() == dest.resolve():      # 이미 제자리에 넣은 경우: 검사만
        from . import validate
        validate.main([str(dest)])
    is_zip = src.is_file() and zipfile.is_zipfile(src)
    if src.is_file() and not is_zip:
        sys.exit(f"폴더나 .zip 파일을 지정하세요: {src}")
    done = _copy_from_zip(src, dest) if is_zip else _copy_from_dir(src, dest)
    if not done:
        sys.exit(f"{src} 에서 cNNN_<유형>_<태그>.mp4 형식의 영상을 찾지 못했습니다")
    for name, how in done:
        print(f"  {how:6s} {name}")
    print(f"영상 {len(done)}개 → {dest}/")

    mine = (dest / "labels.csv").read_text(encoding="utf-8-sig") if (dest / "labels.csv").exists() else None
    theirs = _labels_in_source(src)
    if mine is None and theirs is not None:
        (dest / "labels.csv").write_text(theirs, encoding="utf-8")
        print("labels.csv 없음 → 가져온 쪽 labels.csv를 복사했습니다")
    elif theirs is not None and theirs.strip().splitlines() != mine.strip().splitlines():
        print("[주의] 가져온 쪽 labels.csv가 이 폴더의 labels.csv와 다릅니다. 이 폴더의 것을 그대로 씁니다")

    unknown = [n for n, _ in done if parse_name(Path(n).stem)["clip_id"] not in read_labels(dest / "labels.csv")]
    if unknown:
        print(f"[주의] labels.csv에 없는 영상: {', '.join(unknown)}")

    print("\n규격 검사")
    from . import validate
    try:
        validate.main([str(dest)])
    except SystemExit as e:
        if e.code:
            sys.exit(e.code)
    print(f"\n다음: ./theft run {dest}/")


if __name__ == "__main__":
    main()
