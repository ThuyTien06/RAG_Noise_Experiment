#!/usr/bin/env python3
"""EXP-04 - So sánh Pilot Experiment với Full Experiment.

Chạy SAU evaluate.py cho cả hai lần chạy (cần summary.csv, comparisons.csv,
scored_predictions.csv ở mỗi thư mục):
    python code/compare_pilot_full.py --pilot-dir runs/pilot/pilot_01 --full-dir runs/main/full_01

Không sửa gì trong thư mục pilot. Đầu ra nằm trong <full-dir>/vs_pilot/:
    table_pilot_vs_full.csv        EM/F1/gold retention của 11 condition, pilot cạnh full
    deltas_pilot_vs_full.csv       Δ_noise, Δ_filter, Δ_random của pilot và full (kèm CI 95%)
    reproducibility_pilot_in_full.csv  Full chỉ trên đúng các câu pilot, đối chiếu với pilot_01
    em_pilot_vs_full.png, delta_em_pilot_vs_full.png

Lưu ý khi diễn giải: pilot (n=20) được chọn chặt theo 5 tiêu chí chất lượng nhãn, nên
chênh lệch giữa pilot và full một phần là do chất lượng nhãn, không chỉ do cỡ mẫu.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONDS = ["B0", "B1", "N-I", "N-R", "N-C", "F-I", "F-R", "F-C", "R-I", "R-R", "R-C"]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def num(df, cols):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def table_compare(p_sum, f_sum):
    p = num(p_sum.copy(), ["n_valid", "em_pct", "f1_pct"]).set_index("condition_id")
    f = num(f_sum.copy(), ["n_valid", "em_pct", "f1_pct"]).set_index("condition_id")
    rows = []
    for c in CONDS:
        gp, gf = p.loc[c, "gold_retention_pct"], f.loc[c, "gold_retention_pct"]
        gp = np.nan if gp == "N/A" else float(gp)
        gf = np.nan if gf == "N/A" else float(gf)
        rows.append({
            "condition_id": c,
            "pilot_n": int(p.loc[c, "n_valid"]), "full_n": int(f.loc[c, "n_valid"]),
            "pilot_em": p.loc[c, "em_pct"], "full_em": f.loc[c, "em_pct"],
            "diff_em_full_minus_pilot": round(f.loc[c, "em_pct"] - p.loc[c, "em_pct"], 2),
            "pilot_f1": p.loc[c, "f1_pct"], "full_f1": f.loc[c, "f1_pct"],
            "diff_f1_full_minus_pilot": round(f.loc[c, "f1_pct"] - p.loc[c, "f1_pct"], 2),
            "pilot_gold_retention": gp, "full_gold_retention": gf,
        })
    return pd.DataFrame(rows)


def deltas_compare(p_cmp, f_cmp):
    cols = ["n_paired", "delta", "ci95_low", "ci95_high"]
    p = num(p_cmp.copy(), cols); f = num(f_cmp.copy(), cols)
    key = ["comparison", "noise_type", "metric"]
    m = p[key + cols].merge(f[key + cols], on=key, suffixes=("_pilot", "_full"))
    prod = m.delta_pilot * m.delta_full
    m["direction"] = np.where(m.delta_pilot == 0, "pilot = 0 (không xác định chiều)",
                              np.where(prod > 0, "cùng chiều", "ngược chiều"))
    m["full_inside_pilot_ci"] = (m.delta_full >= m.ci95_low_pilot) & (m.delta_full <= m.ci95_high_pilot)
    m["pilot_ci_excludes_0"] = (m.ci95_low_pilot > 0) | (m.ci95_high_pilot < 0)
    m["full_ci_excludes_0"] = (m.ci95_low_full > 0) | (m.ci95_high_full < 0)
    return m


def reproducibility(p_scored, f_scored):
    p = num(p_scored.copy(), ["em", "f1"]); f = num(f_scored.copy(), ["em", "f1"])
    ids = set(p.question_id)
    f = f[f.question_id.isin(ids)]
    m = p.merge(f, on=["question_id", "condition_id"], suffixes=("_pilot", "_full"))
    rows = []
    for c in CONDS:
        d = m[m.condition_id == c]
        rows.append({
            "condition_id": c, "n_pilot_questions": len(ids), "n_matched": len(d),
            "n_same_raw_output": int((d.raw_output_pilot == d.raw_output_full).sum()),
            "n_same_em": int((d.em_pilot == d.em_full).sum()),
            "pilot_em": round(100 * d.em_pilot.mean(), 2), "full_on_pilot_ids_em": round(100 * d.em_full.mean(), 2),
            "pilot_f1": round(100 * d.f1_pilot.mean(), 2), "full_on_pilot_ids_f1": round(100 * d.f1_full.mean(), 2),
        })
    return pd.DataFrame(rows)


def plots(tab, dl, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(tab)); w = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - w / 2, tab.pilot_em, w, label=f"Pilot (n={tab.pilot_n.iloc[0]})")
    b2 = ax.bar(x + w / 2, tab.full_em, w, label=f"Full (n={tab.full_n.iloc[0]})")
    ax.bar_label(b1, fmt="%.0f", fontsize=7); ax.bar_label(b2, fmt="%.0f", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(tab.condition_id)
    ax.set_xlabel("Condition"); ax.set_ylabel("EM (%, 0–100)"); ax.set_ylim(0, 105)
    ax.set_title("EM by condition: pilot vs full"); ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "em_pilot_vs_full.png", dpi=200); plt.close(fig)

    d = dl[dl.metric == "em_pct_points"]
    noises = ["irrelevant", "relevant", "counterfactual"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, comp, lab in zip(axes, ["delta_noise", "delta_filter", "delta_random"],
                             ["Δ_noise = B1 − N", "Δ_filter = F − N", "Δ_random = F − R"]):
        v = d[d.comparison == comp].set_index("noise_type").reindex(noises)
        x = np.arange(3)
        for j, (sfx, name) in enumerate([("pilot", "Pilot"), ("full", "Full")]):
            err = np.vstack([(v[f"delta_{sfx}"] - v[f"ci95_low_{sfx}"]).values,
                             (v[f"ci95_high_{sfx}"] - v[f"delta_{sfx}"]).values])
            n = int(v[f"n_paired_{sfx}"].iloc[0])
            ax.bar(x + (j - 0.5) * 0.36, v[f"delta_{sfx}"], 0.36, yerr=err, capsize=3, label=f"{name} (n={n})")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(noises); ax.set_xlabel("Noise type"); ax.set_title(lab, fontsize=10)
    axes[0].set_ylabel("ΔEM (percentage points, 95% paired CI)"); axes[0].legend(fontsize=8)
    fig.suptitle("EM differences: pilot vs full", fontsize=10)
    fig.tight_layout(); fig.savefig(outdir / "delta_em_pilot_vs_full.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--full-dir", required=True)
    a = ap.parse_args()
    pd_, fd = Path(a.pilot_dir), Path(a.full_dir)
    out = fd / "vs_pilot"; out.mkdir(parents=True, exist_ok=True)

    tab = table_compare(read(pd_ / "summary.csv"), read(fd / "summary.csv"))
    dl = deltas_compare(read(pd_ / "comparisons.csv"), read(fd / "comparisons.csv"))
    rep = reproducibility(read(pd_ / "scored_predictions.csv"), read(fd / "scored_predictions.csv"))
    tab.to_csv(out / "table_pilot_vs_full.csv", index=False)
    dl.to_csv(out / "deltas_pilot_vs_full.csv", index=False)
    rep.to_csv(out / "reproducibility_pilot_in_full.csv", index=False)
    plots(tab, dl, out)

    cfg_p = json.loads((pd_ / "run_config.json").read_text(encoding="utf-8"))
    cfg_f = json.loads((fd / "run_config.json").read_text(encoding="utf-8"))
    skip = {"date", "manifest_path", "manifest_sha256", "n_questions", "phase", "run_id", "shard"}
    diff = {k: (cfg_p.get(k), cfg_f.get(k)) for k in sorted(set(cfg_p) | set(cfg_f))
            if k not in skip and cfg_p.get(k) != cfg_f.get(k)}
    (out / "config_differences.json").write_text(json.dumps(diff, indent=2, ensure_ascii=False), encoding="utf-8")

    print(tab[["condition_id", "pilot_em", "full_em", "diff_em_full_minus_pilot"]].to_string(index=False))
    print(f"\nTái lập trên {int(rep.n_pilot_questions.iloc[0])} câu pilot: "
          f"output giống {int(rep.n_same_raw_output.sum())}/{int(rep.n_matched.sum())} cặp, "
          f"EM giống {int(rep.n_same_em.sum())}/{int(rep.n_matched.sum())} cặp")
    print("Khác biệt cấu hình (ngoài run/manifest):", diff if diff else "không có")
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()