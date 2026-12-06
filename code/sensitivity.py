#!/usr/bin/env python3
"""EXP-04 - Phân tích độ nhạy cho Full Experiment (theo đề xuất của EXP-05).

Chạy SAU evaluate.py (cần scored_predictions.csv trong run-dir):
    python code/sensitivity.py --run-dir runs/main/full_01 \
        --checks data/full_check/full_auto_checks.csv

Các tập con được xác định HOÀN TOÀN từ cột trong full_auto_checks.csv (nhãn dữ liệu),
không chọn theo kết quả model:
    all                      tất cả câu trong run
    exclude_pilot_validated  bỏ 20 câu pilot đã kiểm chứng (in_pilot_validated)
    auto_clean               câu không vướng lỗi tự động nào (auto_clean)
    cf_no_answer             counterfactual KHÔNG chứa đáp án (counterfactual_has_answer = False);
                             chỉ có ý nghĩa với các điều kiện counterfactual (N-C, F-C, R-C)
    pilot_validated          đúng 20 câu pilot đã kiểm chứng (đối chiếu tái lập với pilot_01)

Đầu ra trong <run-dir>/sensitivity/: subset_summary.csv, subset_comparisons.csv,
subset_ids/<tập>.txt, subset_delta_em.png (+ subset_delta_em.csv).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402

SUBSETS = {
    "all": ("tất cả câu trong run", None),
    "exclude_pilot_validated": ("bỏ 20 câu pilot đã kiểm chứng", lambda d: ~d.in_pilot_validated),
    "auto_clean": ("câu không vướng lỗi tự động nào", lambda d: d.auto_clean),
    "cf_no_answer": ("counterfactual không chứa đáp án", lambda d: ~d.counterfactual_has_answer),
    "pilot_validated": ("20 câu pilot đã kiểm chứng", lambda d: d.in_pilot_validated),
}
NOTES = {"cf_no_answer": "chỉ diễn giải cho điều kiện counterfactual (N-C, F-C, R-C)",
         "pilot_validated": "n=20: chỉ để kiểm tra tái lập, CI rất rộng"}


def load_scored(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ["em", "f1", "input_tokens", "output_tokens", "generation_latency_s",
              "filter_latency_s", "latency_s"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["gold_retained"] = df.gold_retained.map(ev.parse_bool)
    return df


def load_checks(path: Path) -> pd.DataFrame:
    chk = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in ["in_pilot_validated", "auto_clean", "counterfactual_has_answer"]:
        chk[c] = chk[c].str.strip().str.lower().eq("true")
    return chk


def subset_ids(chk: pd.DataFrame, name: str, run_ids: set) -> list:
    _, fn = SUBSETS[name]
    d = chk if fn is None else chk[fn(chk)]
    return sorted(set(d.question_id) & run_ids)


def run_subset(scored, ids, conditions, name, run_id, phase):
    d = scored[scored.question_id.isin(ids)]
    n = len(ids)
    summ = ev.build_summary(d, conditions, n, run_id, phase)
    comp = ev.build_comparisons(d, n, run_id, phase)
    for t in (summ, comp):
        t.insert(0, "subset", name)
        t["note"] = NOTES.get(name, "")
    return summ, comp


def make_plot(comp: pd.DataFrame, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = comp[(comp.metric == "em_pct_points") & comp.subset.isin(
        ["all", "exclude_pilot_validated", "auto_clean", "cf_no_answer"])].copy()
    d.to_csv(outdir / "subset_delta_em.csv", index=False)
    names = ["all", "exclude_pilot_validated", "auto_clean", "cf_no_answer"]
    noises = ["irrelevant", "relevant", "counterfactual"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, comp_name, lab in zip(axes, ["delta_noise", "delta_filter", "delta_random"],
                                  ["Δ_noise = B1 − N", "Δ_filter = F − N", "Δ_random = F − R"]):
        x = np.arange(3); w = 0.2
        for j, nm in enumerate(names):
            v = d[(d.subset == nm) & (d.comparison == comp_name)].set_index("noise_type").reindex(noises)
            err = np.vstack([(v.delta - v.ci95_low).values, (v.ci95_high - v.delta).values])
            n = int(v.n_paired.iloc[0]) if v.n_paired.notna().any() else 0
            ax.bar(x + (j - 1.5) * w, v.delta, w, yerr=err, capsize=2, label=f"{nm} (n={n})")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(noises); ax.set_xlabel("Noise type")
        ax.set_title(lab, fontsize=10)
    axes[0].set_ylabel("ΔEM (percentage points, 95% paired CI)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Sensitivity of EM differences to label-quality subsets "
                 "(cf_no_answer is only meaningful for counterfactual)", fontsize=10)
    fig.tight_layout(); fig.savefig(outdir / "subset_delta_em.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checks", required=True, help="data/full_check/full_auto_checks.csv")
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS), choices=list(SUBSETS))
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    import json
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    conditions = cfg.get("conditions", ev.CONDITIONS)
    scored = load_scored(run_dir / "scored_predictions.csv")
    chk = load_checks(Path(a.checks))
    run_ids = set(scored.question_id)
    missing = run_ids - set(chk.question_id)
    if missing:
        sys.exit(f"{len(missing)} question_id của run không có trong {a.checks}")

    out = run_dir / "sensitivity"
    (out / "subset_ids").mkdir(parents=True, exist_ok=True)
    sums, comps = [], []
    for name in a.subsets:
        ids = subset_ids(chk, name, run_ids)
        (out / "subset_ids" / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        s, c = run_subset(scored, ids, conditions, name, cfg["run_id"], cfg["phase"])
        sums.append(s); comps.append(c)
        print(f"{name:26s} n={len(ids)}")
    summary = pd.concat(sums, ignore_index=True)
    comparisons = pd.concat(comps, ignore_index=True)
    summary.to_csv(out / "subset_summary.csv", index=False)
    comparisons.to_csv(out / "subset_comparisons.csv", index=False)
    if set(["all", "exclude_pilot_validated", "auto_clean", "cf_no_answer"]) <= set(a.subsets):
        make_plot(comparisons, out)
    piv = summary.pivot(index="subset", columns="condition_id", values="em_pct")
    print(piv[[c for c in conditions if c in piv.columns]].round(1).to_string())
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()