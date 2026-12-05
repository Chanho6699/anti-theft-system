"""보고서용 그래프 (Ablation · 실험군 비교) — outputs/plan2_vlm/abl_*/sweep.csv 를 읽어 PNG로 저장.

    python report/make_charts.py

규칙: 축 하나(지표마다 패널 분리), 실험군 색 고정(B1 파랑 · P 주황 · B3 청록), 값 라벨은 막대 위에만.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "plan2_vlm"
OUT = ROOT / "report" / "figures"
N_CLIPS = len(list((ROOT / "clips").glob("*.mp4"))) or 35
BASE_T_HIGH = 0.52

POLICY_COLOR = {"B1": "#257de0", "P": "#f47230", "B3": "#00b894"}
ONE = "#257de0"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def _font() -> None:
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                         "axes.titlesize": 11, "font.size": 9})


def load(tag: str) -> List[Dict[str, str]]:
    path = next(SRC.glob(f"{tag}*/sweep.csv"))
    return list(csv.DictReader(open(path, encoding="utf-8")))


def _style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def _bars(ax, labels, values, color, fmt="{:.1f}") -> None:
    bars = ax.bar(labels, values, color=color, width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points", color=TEXT, fontsize=9)


def panels(rows, xlabels, metrics, title, name) -> Path:
    """단일 실험군(P) 실험: 지표별 패널."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.0))
    for ax, (key, ylabel, fmt, scale) in zip(axes, metrics):
        _bars(ax, xlabels, [float(r[key]) * scale for r in rows], ONE, fmt)
        _style(ax, ylabel)
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, name)


def grouped(rows, title, name, xfmt="t_high={}") -> Path:
    """값별로 실험군 막대 + 상위 판정 호출 수 패널 (B 애매 구간 폭, F VLM 조합 판정)."""
    vals = sorted({r["value"] for r in rows}, key=float)
    pols = [p for p in ("B1", "P", "B3") if any(r["policy"] == p for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    w = 0.26
    for k, (key, ylabel, fmt) in enumerate((("score", f"점수 ({N_CLIPS}클립)", "{:.1f}"), ("heavy_calls", "상위 판정 호출 수", "{:.0f}"))):
        ax = axes[k]
        for j, p in enumerate(pols):
            ys = [float(next(r[key] for r in rows if r["value"] == v and r["policy"] == p)) for v in vals]
            xs = [i + (j - (len(pols) - 1) / 2) * w for i in range(len(vals))]
            bars = ax.bar(xs, ys, w * 0.92, color=POLICY_COLOR[p], label=p, edgecolor="white", linewidth=1.5)
            for b, y in zip(bars, ys):
                ax.annotate(fmt.format(y), (b.get_x() + b.get_width() / 2, y), ha="center", va="bottom",
                            xytext=(0, 2), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(vals)), [xfmt.format(v) for v in vals])
        _style(ax, ylabel)
    axes[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.16))
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    return _save(fig, name)


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    _font()
    common = [("score", f"점수 ({N_CLIPS}클립)", "{:.1f}", 1), ("mean_abs_dt", "평균 반출 시각 오차 (s)", "{:.2f}", 1),
              ("mean_ms_per_clip", "클립당 처리 (s)", "{:.1f}", 0.001)]
    out = []
    a = load("abl_A_debounce")
    out.append(panels(a, [f"{float(r['value']):.1f}s" for r in a], common,
                      "Ablation A · 사라짐 확정 대기(debounce)", "abl_A_debounce"))
    out.append(grouped(load("abl_B_band"), "Ablation B · 애매 구간 폭(t_high) — 실험군별", "abl_B_band"))
    c = load("abl_C_gate")
    out.append(panels(c, ["게이트 켬" if r["value"] == "true" else "게이트 끔" for r in c],
                      common + [("yolo_runs", "YOLO 실행 횟수", "{:.0f}", 1)],
                      "Ablation C · S0→S1 게이트", "abl_C_gate"))
    d = load("abl_D_chroma")
    out.append(panels(d, ["색 차이 끔" if float(r["value"]) == 0 else "색 차이 켬" for r in d], common,
                      "Ablation D · S0 색(Lab a,b) 차이", "abl_D_chroma"))
    e = load("abl_E_refine")
    out.append(panels(e, ["보정 켬" if r["value"] == "true" else "보정 끔" for r in e], common,
                      "Ablation E · 반출 시각 보정(물체 존재 인증)", "abl_E_refine"))
    out.append(grouped(load("abl_F_views"), "Ablation F · VLM 조합 판정 (crop 묶음 수)", "abl_F_views",
                       "묶음 {}개"))
    # 기본 설정의 실험군 비교 (B 실험의 기준 t_high 행)
    base = [r for r in load("abl_B_band") if float(r["value"]) == BASE_T_HIGH]
    base.sort(key=lambda r: ["B1", "P", "B3"].index(r["policy"]))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for ax, (key, ylabel, fmt, scale) in zip(axes, [("score", f"점수 ({N_CLIPS}클립)", "{:.1f}", 1),
                                                    ("heavy_calls", "상위 판정 호출 수", "{:.0f}", 1),
                                                    ("mean_ms_per_clip", "클립당 처리 (s)", "{:.1f}", 0.001)]):
        _bars(ax, [r["policy"] for r in base], [float(r[key]) * scale for r in base],
              [POLICY_COLOR[r["policy"]] for r in base], fmt)
        _style(ax, ylabel)
    fig.suptitle("실험군 비교 (2안 VLM, 기본 설정)", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    out.append(_save(fig, "policy_compare"))
    for p in out:
        print("→", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
