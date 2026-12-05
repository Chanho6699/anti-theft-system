"""공지(1124ver p19–20) 형식의 Ablation 보조 계산 — Jetson 실행 결과(outputs/plan2_vlm/abl_*)만 사용, 재실행 없음.

    python report/ablation_extra.py

1) 애매 구간 폭 곡선: B3 실행 결과에는 반출마다 경량 판정 거리·플래그와 상위 판정 결과가 모두 기록돼 있다.
   P의 판정은 '경량 판정이 애매 구간 밖이면 즉시 결론, 안이면 상위 판정'이므로 (S0–S2는 실험군 간 동일)
   임의의 (t_low, t_high)에서 P의 결과·호출 수를 정확히 재현할 수 있다. 실제 실행한 3단계로 먼저 검증한다.
2) debounce: N2·N4 오경보, T5 Recall, 판정 지연(반출 확정 시각 − 정답 반출 시각).
3) 특징: 경량만(B1) ↔ 경량 + 상위(P)의 T2–T4 유형별 정확도와 상위 판정 호출 수.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "plan2_vlm"
OUT = ROOT / "report" / "figures"
W = {"correct": 1.0, "unknown": 0.5, "false_alarm": 0.0, "miss": -0.5, "wrong_time": 0.0}
T_TOL = 1.0
BASE = "0.52"          # 기준 설정의 t_high
N_CLIPS = len(list((ROOT / "clips").glob("*.mp4"))) or 35


def labels() -> Dict[str, Dict[str, str]]:
    return {r["clip_id"]: r for r in csv.DictReader(open(ROOT / "clips" / "labels.csv", encoding="utf-8"))}


def outcome(pred: str, t_pred: Optional[float], lab: Dict[str, str]) -> str:
    if lab["answer"] == "THEFT":
        if pred == "THEFT":
            gt = lab["t_take"]
            if gt in ("", "-") or (t_pred is not None and abs(t_pred - float(gt)) <= T_TOL):
                return "correct"
            return "wrong_time"
        return "unknown" if pred == "UNKNOWN" else "miss"
    return "false_alarm" if pred == "THEFT" else ("unknown" if pred == "UNKNOWN" else "correct")


def load_runs(run_dir: Path, policy: str) -> Dict[str, Dict]:
    out = {}
    for f in run_dir.glob("clips/*.json"):
        rs = json.load(open(f, encoding="utf-8"))
        rs = rs if isinstance(rs, list) else list(rs.values())
        out[f.stem.split("_")[0]] = next(r for r in rs if r["policy"] == policy)
    return out


# ---------------------------------------------------------------------- 1) 애매 구간 폭
def _p_on_take(o: Dict, t_low: float, t_high: float) -> Tuple[str, bool]:
    """반출 1건의 B3 기록 → 주어진 애매 구간에서 P의 (판정, 상위 판정 호출 여부)."""
    if o["path"] != "escalate":                         # 주인 track / 정보 부족 → 경량·상위 판정 안 함
        return o["verdict"], False
    d, flags = o["light_d"], set(o["light_flags"] or [])
    if d is None or flags & {"few_crops", "truncated", "no_features"}:
        light = "AMBIGUOUS"
    elif d >= t_high:
        light = "THEFT"
    elif d < t_low and "dark" not in flags:
        light = "OWNER"
    else:
        light = "AMBIGUOUS"
    if light != "AMBIGUOUS":
        return light, False
    return (o["heavy"]["verdict"] if o.get("heavy") else "UNKNOWN"), True


def simulate_p(b3: Dict, t_low: float, t_high: float) -> Tuple[str, Optional[float], int]:
    """B3 결과(클립) → 주어진 애매 구간에서 P의 (최종 판정, 반출 시각, 상위 판정 호출 수).
    호출 수는 나중에 '되돌려 놓음'으로 취소된 반출까지 모든 반출을 센다 (실제 실행과 같은 기준)."""
    takes = [e for e in b3["events"] if e["kind"] == "taken"]
    calls = sum(_p_on_take(e["outcomes"]["B3"], t_low, t_high)[1] for e in takes)
    if b3["path"] not in ("escalate", "fast", "light_forced"):   # 최종 반출 없음 등 → 실험군 무관
        return b3["verdict"], b3["t_take"], calls
    v, _ = _p_on_take([e for e in takes][-1]["outcomes"]["B3"], t_low, t_high)
    return v, b3["t_take"], calls


def band_curve(lab) -> List[Dict]:
    b3 = load_runs(next(SRC.glob("abl_B_band")) / f"light.t_high={BASE}", "B3")
    rows = []
    for th in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.70, 0.80]:
        score, calls, correct, fa, miss = 0.0, 0, 0, 0, 0
        for cid, r in b3.items():
            v, t, called = simulate_p(r, 0.12, th)
            oc = outcome(v, t, lab[cid])
            score += W[oc]; calls += called; correct += oc == "correct"
            fa += oc == "false_alarm"; miss += oc == "miss"
        rows.append({"t_high": th, "width": round(th - 0.12, 2), "score": score, "accuracy": correct / len(b3),
                     "heavy_calls": calls, "false_alarm": fa, "miss": miss})
    return rows


def verify_band(lab) -> None:
    """시뮬레이션이 실제 P 실행(0.45/0.52/0.60)과 같은지 확인."""
    sweep = {(r["value"], r["policy"]): r for r in csv.DictReader(open(next(SRC.glob("abl_B_band")) / "sweep.csv",
                                                                         encoding="utf-8"))}
    b3 = load_runs(next(SRC.glob("abl_B_band")) / f"light.t_high={BASE}", "B3")
    for th in ("0.45", BASE, "0.6"):
        score, calls = 0.0, 0
        for cid, r in b3.items():
            v, t, called = simulate_p(r, 0.12, float(th))
            score += W[outcome(v, t, lab[cid])]; calls += called
        real = sweep[(th, "P")]
        print(f"  검증 t_high={th}: 재현 점수 {score:.1f} / 실제 {real['score']} · 재현 호출 {calls} / 실제 {real['heavy_calls']}")


# ---------------------------------------------------------------------- 2) debounce
def debounce_metrics(lab) -> List[Dict]:
    rows = []
    base = next(SRC.glob("abl_A_debounce"))
    for sub in sorted(base.glob("fsm.debounce_sec=*"), key=lambda p: float(p.name.split("=")[1])):
        runs = load_runs(sub, "P")
        n24 = [c for c in runs if lab[c]["type"][:2] in ("N2", "N4")]
        t5 = [c for c in runs if lab[c]["type"][:2] == "T5"]
        fa = sum(runs[c]["verdict"] == "THEFT" for c in n24)
        t5_ok = sum(outcome(runs[c]["verdict"], runs[c]["t_take"], lab[c]) == "correct" for c in t5)
        lat = []
        for c, r in runs.items():
            if lab[c]["answer"] != "THEFT" or lab[c]["t_take"] in ("", "-"):
                continue
            tk = [e for e in r["events"] if e["kind"] == "taken" and not e.get("same_track")]
            if tk:
                lat.append(tk[-1]["t"] - float(lab[c]["t_take"]))
        rows.append({"debounce": float(sub.name.split("=")[1]), "n2n4_fa": fa, "n2n4_n": len(n24),
                     "t5_recall": t5_ok / max(1, len(t5)), "t5_n": len(t5),
                     "latency_mean": sum(lat) / max(1, len(lat)), "latency_max": max(lat) if lat else 0.0})
    return rows


# ---------------------------------------------------------------------- 3) 특징
def feature_table(lab) -> List[Dict]:
    run = next(SRC.glob("abl_B_band")) / f"light.t_high={BASE}"
    rows = []
    for pol in ("B1", "P"):
        runs = load_runs(run, pol)
        row = {"policy": pol}
        for t in ("T1", "T2", "T3", "T4", "T5"):
            cs = [c for c in runs if lab[c]["type"][:2] == t]
            row[t] = (sum(outcome(runs[c]["verdict"], runs[c]["t_take"], lab[c]) == "correct" for c in cs), len(cs))
        row["calls"] = sum(r["heavy_calls"] for r in runs.values())
        rows.append(row)
    return rows


def plot_band(rows) -> Path:
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
    xs = [r["width"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for ax, key, ylabel, fmt in ((axes[0], "score", f"점수 ({N_CLIPS}클립)", "{:.1f}"),
                                 (axes[1], "heavy_calls", "상위 판정 호출 수", "{:.0f}")):
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color="#f47230", linewidth=2, marker="o", markersize=6)
        cur = next(i for i, r in enumerate(rows) if abs(r["t_high"] - float(BASE)) < 1e-9)
        ax.plot([xs[cur]], [ys[cur]], marker="o", markersize=10, markerfacecolor="white", markeredgecolor="#f47230",
                markeredgewidth=2)
        ax.annotate(f"기본 {fmt.format(ys[cur])}", (xs[cur], ys[cur]), xytext=(6, -14), textcoords="offset points",
                    color="#191919")
        ax.set_xlabel("애매 구간 폭 (t_high - t_low, t_low = 0.12)")
        ax.set_ylabel(ylabel)
        ax.grid(color="#e7e7e7", linewidth=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("애매 구간 폭에 따른 P의 점수와 상위 판정 호출 (B3 기록으로 재현, 실제 3단계 실행과 일치 확인)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    path = OUT / "abl_B_band_curve.png"
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    lab = labels()
    print("[1] 애매 구간 폭 곡선")
    verify_band(lab)
    rows = band_curve(lab)
    for r in rows:
        print(f"  t_high={r['t_high']:.2f} 폭={r['width']:.2f} 점수={r['score']:.1f} 정확도={r['accuracy']:.3f} "
              f"호출={r['heavy_calls']} 오경보={r['false_alarm']} 놓침={r['miss']}")
    print("  →", plot_band(rows).relative_to(ROOT))
    print("[2] debounce")
    for r in debounce_metrics(lab):
        print(f"  {r['debounce']:.1f}s  N2·N4 오경보 {r['n2n4_fa']}/{r['n2n4_n']}  T5 Recall {r['t5_recall']:.2f} "
              f"({r['t5_n']}개)  판정 지연 평균 {r['latency_mean']:.2f}s 최대 {r['latency_max']:.2f}s")
    print("[3] 특징: 경량만 vs 경량+상위 (유형별 정답/개수)")
    for r in feature_table(lab):
        print(f"  {r['policy']:2s} " + " ".join(f"{t} {r[t][0]}/{r[t][1]}" for t in ('T1', 'T2', 'T3', 'T4', 'T5'))
              + f"  상위 호출 {r['calls']}")


if __name__ == "__main__":
    main()
