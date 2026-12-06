#!/usr/bin/env python3
"""EXP-04 - Chấm điểm và phân tích kết quả pilot/main.

Chạy từ thư mục gốc dự án:
    python code/evaluate.py --run-dir runs/pilot/pilot_01 \
        --manifest data/manifest_pilot_validated.jsonl

Đầu vào : <run-dir>/raw_predictions.csv, <run-dir>/run_config.json, manifest validated
Đầu ra  : <run-dir>/scored_predictions.csv, summary.csv, comparisons.csv,
          error_analysis.csv, manual_check_sample.csv, results_table.csv,
          completeness_report.json, plots/*.png + plots/*.csv
"""
import argparse
import hashlib
import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["B0", "B1", "N-I", "N-R", "N-C", "F-I", "F-R", "F-C", "R-I", "R-R", "R-C"]
NOISE_NAMES = {"I": "irrelevant", "R": "relevant", "C": "counterfactual"}


# --------------------------------------------------------------------------- #
# Metric: EM / token-F1 (chuẩn hóa theo Experiment_Design: lowercase, bỏ dấu câu
# tiếng Anh, bỏ mạo từ a/an/the, gộp whitespace; lấy max theo references)
# --------------------------------------------------------------------------- #
def normalize_answer(s) -> str:
    s = "" if s is None else str(s)
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, ref) -> float:
    return float(normalize_answer(pred) == normalize_answer(ref))


def token_f1(pred, ref) -> float:
    p, r = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    common = Counter(p) & Counter(r)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec, rec = n_same / len(p), n_same / len(r)
    return 2 * prec * rec / (prec + rec)


def score_against_refs(pred, refs):
    """Trả về (em, f1) = max theo các reference."""
    refs = [refs] if isinstance(refs, str) else list(refs)
    if not refs:
        return 0.0, 0.0
    return (max(exact_match(pred, r) for r in refs),
            max(token_f1(pred, r) for r in refs))


# --------------------------------------------------------------------------- #
# Đọc dữ liệu
# --------------------------------------------------------------------------- #
def load_manifest(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    if df.question_id.duplicated().any():
        raise SystemExit("Manifest có question_id trùng.")
    return df


def apply_shard(manifest: pd.DataFrame, shard) -> pd.DataFrame:
    """run_config.json ghi shard=[start, end] khi chạy một đoạn manifest (run_experiment --start/--end).
    Chỉ đối chiếu với đúng đoạn đó, không phải cả manifest."""
    if not shard:
        return manifest
    start, end = shard
    if not start and end is None:
        return manifest
    return manifest.iloc[(start or 0):end].reset_index(drop=True)


def load_raw(path: Path) -> pd.DataFrame:
    # keep_default_na=False: tránh pandas biến output hợp lệ như "None"/"NA" thành NaN
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ["input_tokens", "output_tokens", "generation_latency_s", "filter_latency_s"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def parse_bool(x):
    x = str(x).strip().lower()
    return True if x == "true" else False if x == "false" else np.nan


def sha256_file(path: Path, normalize_eol: bool = False) -> str:
    """normalize_eol=True: đổi CRLF->LF trước khi băm (file tải/zip từ Windows có CRLF,
    còn hash trong run_config được tính trên bản LF)."""
    b = path.read_bytes()
    if normalize_eol:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- #
# Kiểm tra đầy đủ + chấm điểm
# --------------------------------------------------------------------------- #
def check_completeness(raw, manifest, conditions, run_cfg, manifest_path):
    ids = list(manifest.question_id)
    expected = {(q, c) for q in ids for c in conditions}
    got = list(zip(raw.question_id, raw.condition_id))
    dup = [k for k, n in Counter(got).items() if n > 1]
    missing = sorted(expected - set(got))
    extra = sorted(set(got) - expected)
    rep = {
        "run_id": run_cfg.get("run_id"),
        "phase": run_cfg.get("phase"),
        "n_questions": len(ids),
        "n_conditions": len(conditions),
        "n_expected_rows": len(expected),
        "n_rows": len(raw),
        "n_status_ok": int((raw.status == "ok").sum()),
        "n_status_not_ok": int((raw.status != "ok").sum()),
        "duplicates": [list(k) for k in dup],
        "missing": [list(k) for k in missing],
        "extra_not_in_manifest": [list(k) for k in extra],
        "manifest_sha256_actual": sha256_file(manifest_path),
        "manifest_sha256_actual_lf": sha256_file(manifest_path, normalize_eol=True),
        "manifest_sha256_in_run_config": run_cfg.get("manifest_sha256"),
    }
    rep["manifest_hash_match"] = run_cfg.get("manifest_sha256") in (
        rep["manifest_sha256_actual"], rep["manifest_sha256_actual_lf"])
    rep["complete"] = bool(not dup and not missing and not extra and rep["n_status_not_ok"] == 0
                           and rep["manifest_hash_match"])
    return rep


def score_predictions(raw, manifest, run_id, phase):
    refs = dict(zip(manifest.question_id, manifest.answers))
    out = raw.copy()
    out["references"] = out.question_id.map(lambda q: json.dumps(refs.get(q, []), ensure_ascii=False))
    out["normalized_answer"] = out.raw_output.map(normalize_answer)
    ems, f1s = [], []
    for _, r in out.iterrows():
        if r.status != "ok" or r.question_id not in refs:
            # Lỗi hạ tầng KHÔNG bị chấm 0: để trống, loại khỏi n_valid.
            ems.append(np.nan); f1s.append(np.nan)
        else:
            # Output rỗng của model (status ok) vẫn được chấm -> 0 nếu không khớp.
            e, f = score_against_refs(r.raw_output, refs[r.question_id])
            ems.append(e); f1s.append(f)
    out["em"], out["f1"] = ems, f1s
    out["gold_retained"] = out.gold_retained.map(parse_bool)
    out["latency_s"] = out.generation_latency_s.fillna(0) + out.filter_latency_s.fillna(0)
    out["run_id"] = run_id
    out["phase"] = phase
    cols = ["run_id", "phase", "question_id", "condition_id", "raw_output", "normalized_answer",
            "references", "em", "f1", "gold_retained", "latency_s", "generation_latency_s",
            "filter_latency_s", "input_tokens", "output_tokens", "status", "error_message"]
    return out[cols]


# --------------------------------------------------------------------------- #
# summary.csv
# --------------------------------------------------------------------------- #
def build_summary(scored, conditions, n_questions, run_id, phase):
    rows = []
    for c in conditions:
        d = scored[scored.condition_id == c]
        v = d[d.status == "ok"]
        gr = "N/A" if c == "B0" else (round(100 * v.gold_retained.dropna().astype(bool).mean(), 2)
                                       if len(v) else np.nan)
        rows.append({
            "phase": phase, "run_id": run_id, "condition_id": c,
            "n_expected": n_questions, "n_valid": len(v), "n_failed": n_questions - len(v),
            "em_pct": round(100 * v.em.mean(), 2) if len(v) else np.nan,
            "f1_pct": round(100 * v.f1.mean(), 2) if len(v) else np.nan,
            "gold_retention_pct": gr,
            "mean_latency_s": round(v.latency_s.mean(), 4),
            "median_latency_s": round(v.latency_s.median(), 4),
            "mean_generation_latency_s": round(v.generation_latency_s.mean(), 4),
            "mean_filter_latency_s": round(v.filter_latency_s.mean(), 4),
            "mean_input_tokens": round(v.input_tokens.mean(), 1),
            "median_input_tokens": v.input_tokens.median(),
            "mean_output_tokens": round(v.output_tokens.mean(), 2),
            "median_output_tokens": v.output_tokens.median(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# comparisons.csv (paired, bootstrap CI)
# --------------------------------------------------------------------------- #
def paired_bootstrap_ci(diff, n_boot=10000, seed=42, alpha=0.05):
    diff = np.asarray(diff, dtype=float)
    if len(diff) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def comparison_specs():
    specs = []
    for k in "IRC":
        specs.append(("delta_noise", "B1", f"N-{k}", NOISE_NAMES[k]))      # B1 - N
    for k in "IRC":
        specs.append(("delta_filter", f"F-{k}", f"N-{k}", NOISE_NAMES[k]))  # F - N
    for k in "IRC":
        specs.append(("delta_random", f"F-{k}", f"R-{k}", NOISE_NAMES[k]))  # F - R
    return specs


def build_comparisons(scored, n_questions, run_id, phase):
    ok = scored[scored.status == "ok"]
    rows = []
    for name, a, b, noise in comparison_specs():
        for metric in ["em", "f1"]:
            pa = ok[ok.condition_id == a].set_index("question_id")[metric]
            pb = ok[ok.condition_id == b].set_index("question_id")[metric]
            ids = pa.index.intersection(pb.index)          # chỉ giao ID hợp lệ
            diff = (pa.loc[ids] - pb.loc[ids]) * 100
            lo, hi = paired_bootstrap_ci(diff.values)
            rows.append({
                "phase": phase, "run_id": run_id, "comparison": name, "noise_type": noise,
                "minuend": a, "subtrahend": b, "metric": metric + "_pct_points",
                "n_paired": len(ids), "n_expected": n_questions,
                "mean_minuend": round(pa.loc[ids].mean() * 100, 2) if len(ids) else np.nan,
                "mean_subtrahend": round(pb.loc[ids].mean() * 100, 2) if len(ids) else np.nan,
                "delta": round(diff.mean(), 2) if len(ids) else np.nan,
                "ci95_low": round(lo, 2) if not np.isnan(lo) else np.nan,
                "ci95_high": round(hi, 2) if not np.isnan(hi) else np.nan,
                "n_better": int((diff > 0).sum()), "n_worse": int((diff < 0).sum()),
                "n_tie": int((diff == 0).sum()),
                "bootstrap": "paired, 10000 resamples, seed 42",
                "status": "ok" if len(ids) == n_questions else "partial",
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# error_analysis.csv: chọn ID cố định theo quy tắc (không theo số liệu tổng hợp);
# nhãn lỗi + giải thích do người phân tích điền tay.
# --------------------------------------------------------------------------- #
def write_protected(df, path: Path, label_cols, **to_csv_kw):
    """Ghi df vào path. Nếu path đã tồn tại và người dùng đã điền tay ở label_cols,
    KHÔNG ghi đè: ghi sang <tên>.auto.csv và báo. Tránh mất nhãn/đối chiếu thủ công khi chạy lại."""
    path = Path(path)
    if path.exists():
        try:
            old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            filled = any(c in old.columns and (old[c].str.strip() != "").any() for c in label_cols)
        except Exception:
            filled = True
        if filled:
            alt = path.with_name(path.stem + ".auto" + path.suffix)
            df.to_csv(alt, index=False, **to_csv_kw)
            print(f"[giữ nguyên] {path.name} đã có phần điền tay -> bản tự sinh ghi vào {alt.name}")
            return alt
    df.to_csv(path, index=False, **to_csv_kw)
    return path


def _passages(row):
    try:
        roles = json.loads(row["context_roles"]) if row["context_roles"] else []
        texts = json.loads(row["context_passages"]) if row["context_passages"] else []
    except Exception:
        roles, texts = [], []
    return roles, texts


def _excerpt(t, n=300):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n] + "…"


def _gold_window(golden, refs, n=150):
    text = " ".join(str(golden.get("text", "") if isinstance(golden, dict) else golden).split())
    low = text.lower()
    for r in sorted((str(x) for x in refs), key=len, reverse=True):
        i = low.find(r.lower())
        if r and i >= 0:
            a, b = max(0, i - n), min(len(text), i + len(r) + n)
            return ("…" if a > 0 else "") + text[a:b] + ("…" if b < len(text) else "")
    return text[:300] + ("…" if len(text) > 300 else "")


def build_error_analysis(scored, raw, manifest, max_rows=10, sampling="first", seed=42):
    sc = scored.set_index(["question_id", "condition_id"])
    rw = raw.set_index(["question_id", "condition_id"])
    refs = dict(zip(manifest.question_id, manifest.answers))
    qids = sorted(manifest.question_id)
    cands = []

    def get(q, c):
        return sc.loc[(q, c)] if (q, c) in sc.index else None

    # (1) clean đúng / noisy sai, (2) filtered mất gold trong khi clean đúng
    for kind in ["clean_right_noisy_wrong", "filter_lost_gold"]:
        for q in qids:
            clean = get(q, "B1")
            if clean is None or clean.status != "ok" or not clean.em == 1.0:
                continue
            for k in "CRI":                                  # ưu tiên counterfactual
                if kind == "clean_right_noisy_wrong":
                    cmp_c = f"N-{k}"
                    r = get(q, cmp_c)
                    if r is not None and r.status == "ok" and r.em == 0.0:
                        cands.append((kind, q, cmp_c, f"F-{k}"))
                else:
                    cmp_c = f"F-{k}"
                    r = get(q, cmp_c)
                    if r is not None and r.status == "ok" and r.gold_retained is False:
                        cands.append((kind, q, cmp_c, f"N-{k}"))

    kinds = ["clean_right_noisy_wrong", "filter_lost_gold"]
    by_kind = {k: [c for c in cands if c[0] == k] for k in kinds}
    man_idx = manifest.set_index("question_id")
    block_of = {q: int(man_idx.loc[q, "source_index"]) // 1000 if "source_index" in man_idx.columns else 0
                for q in qids}

    if sampling == "first":
        # (pilot) xen kẽ hai loại, lấy theo thứ tự ID, bỏ trùng (question, condition so sánh)
        picked, seen = [], set()
        i = 0
        while len(picked) < max_rows and (by_kind[kinds[0]] or by_kind[kinds[1]]):
            kind = kinds[i % 2]
            i += 1
            lst = by_kind[kind]
            while lst:
                c = lst.pop(0)
                if (c[1], c[2]) not in seen:
                    seen.add((c[1], c[2])); picked.append(c); break
    else:
        # (full) ngẫu nhiên có seed cố định, chia đều theo khối 1000 câu (source_index // 1000),
        # mỗi loại lỗi một nửa số ca, mỗi câu hỏi chỉ xuất hiện một lần. Không dựa vào kết quả tổng hợp.
        rng = random.Random(seed)
        picked, seen_q = [], set()
        quota = {kinds[0]: (max_rows + 1) // 2, kinds[1]: max_rows // 2}
        for ki, kind in enumerate(kinds):
            blocks = sorted({block_of[c[1]] for c in by_kind[kind]})
            per = {b: [c for c in by_kind[kind] if block_of[c[1]] == b] for b in blocks}
            for b in blocks:
                rng.shuffle(per[b])
            rot = ki % len(blocks) if blocks else 0
            order = blocks[rot:] + blocks[:rot]
            n = 0
            while n < quota[kind] and any(per[b] for b in blocks):
                for b in order:
                    if n >= quota[kind]:
                        break
                    while per[b]:
                        c = per[b].pop()
                        if c[1] not in seen_q:
                            seen_q.add(c[1]); picked.append(c); n += 1
                            break

    rows = []
    for kind, q, cmp_c, other_c in picked:
        cmp_raw = rw.loc[(q, cmp_c)]
        roles, texts = _passages(cmp_raw)
        gold = " | ".join(_excerpt(t) for r, t in zip(roles, texts) if r == "gold")
        if not gold:                       # F-x đã bỏ gold: lấy gold từ manifest, cắt quanh đáp án
            gold = _gold_window(man_idx.loc[q, "golden"], refs[q])
        noise = " | ".join(f"[{r}] {_excerpt(t)}" for r, t in zip(roles, texts) if r != "gold")
        # 3 output: clean (B1), noisy (N-x), filter (F-x)
        k = cmp_c.split("-")[1]
        out = lambda c: get(q, c)
        rows.append({
            "question_id": q,
            "block": block_of[q],
            "question": man_idx.loc[q, "question"],
            "references": json.dumps(refs[q], ensure_ascii=False),
            "selection_reason": kind,
            "condition_compared": f"B1 vs {cmp_c}" if kind == "clean_right_noisy_wrong" else f"B1 vs {cmp_c} (vs N-{k})",
            "gold_excerpt": gold,
            "noise_excerpt": noise,
            "output_clean_B1": out("B1").raw_output,
            "output_noisy": out(f"N-{k}").raw_output,
            "output_filter": out(f"F-{k}").raw_output,
            "em_f1_clean": f"{out('B1').em:.0f}/{out('B1').f1:.2f}",
            "em_f1_noisy": f"{out(f'N-{k}').em:.0f}/{out(f'N-{k}').f1:.2f}",
            "em_f1_filter": f"{out(f'F-{k}').em:.0f}/{out(f'F-{k}').f1:.2f}",
            "gold_retained_filter": out(f"F-{k}").gold_retained,
            "error_label": "",          # ĐIỀN TAY: tin đáp án sai / không dùng gold / sai định dạng / thiếu evidence / khác
            "explanation": "",          # ĐIỀN TAY: dẫn chứng từ passage + output
            "limitation": ("Mẫu nhỏ chọn theo quy tắc cố định; nhãn lỗi gán thủ công, không suy luận nhân quả."
                           if sampling == "first" else
                           f"Mẫu ngẫu nhiên có seed={seed}, chia đều theo khối; không đại diện tỷ lệ lỗi chung; nhãn gán thủ công."),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Biểu đồ
# --------------------------------------------------------------------------- #
def make_plots(summary, comparisons, outdir: Path, run_id, phase):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    n = int(summary.n_valid.min()) if len(summary) else 0
    title_tail = f"({phase}, run {run_id}, n={n} per condition)"

    # 1) EM/F1 theo cấu hình
    s = summary.copy()
    s.to_csv(outdir / "plot_em_f1_by_condition.csv", index=False)
    x = np.arange(len(s)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b1 = ax.bar(x - w / 2, s.em_pct, w, label="EM (%)")
    b2 = ax.bar(x + w / 2, s.f1_pct, w, label="F1 (%)")
    ax.bar_label(b1, fmt="%.0f", fontsize=8); ax.bar_label(b2, fmt="%.0f", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(s.condition_id)
    ax.set_ylabel("Score (%, 0–100)"); ax.set_xlabel("Condition")
    ax.set_ylim(0, 105)
    ax.set_title(f"EM / F1 by condition {title_tail}")
    ax.legend(); fig.tight_layout()
    fig.savefig(outdir / "em_f1_by_condition.png", dpi=200); plt.close(fig)

    # 2) Gain (Δ_filter, Δ_random) và gold retention theo loại nhiễu
    g = comparisons[comparisons.comparison.isin(["delta_filter", "delta_random"])
                    & (comparisons.metric == "f1_pct_points")]
    ret = summary[summary.condition_id.isin(["F-I", "F-R", "F-C", "R-I", "R-R", "R-C"])].copy()
    ret["noise_type"] = ret.condition_id.str[-1].map(NOISE_NAMES)
    ret["method"] = ret.condition_id.str[0].map({"F": "similarity filter", "R": "random keep"})
    ret["gold_retention_pct"] = pd.to_numeric(ret.gold_retention_pct)
    noises = ["irrelevant", "relevant", "counterfactual"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for j, (name, lab) in enumerate([("delta_filter", "Δ_filter = F − N"), ("delta_random", "Δ_random = F − R")]):
        v = g[g.comparison == name].set_index("noise_type").reindex(noises)
        err = np.vstack([(v.delta - v.ci95_low).values, (v.ci95_high - v.delta).values])
        axes[0].bar(x + (j - 0.5) * 0.36, v.delta, 0.36, yerr=err, capsize=3, label=lab)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(noises)
    axes[0].set_ylabel("ΔF1 (percentage points, 95% paired CI)"); axes[0].set_xlabel("Noise type")
    axes[0].set_title(f"Gain of filtering {title_tail}", fontsize=9); axes[0].legend(fontsize=8)
    for j, m in enumerate(["similarity filter", "random keep"]):
        v = ret[ret.method == m].set_index("noise_type").reindex(noises)
        axes[1].bar(x + (j - 0.5) * 0.36, v.gold_retention_pct, 0.36, label=m)
    axes[1].set_xticks(x); axes[1].set_xticklabels(noises)
    axes[1].set_ylim(0, 105); axes[1].set_ylabel("Gold retention (% of questions)")
    axes[1].set_xlabel("Noise type"); axes[1].set_title(f"Gold retention {title_tail}", fontsize=9)
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outdir / "gain_and_retention_by_noise.png", dpi=200); plt.close(fig)
    g.to_csv(outdir / "plot_gain_by_noise.csv", index=False)
    ret.to_csv(outdir / "plot_retention_by_noise.csv", index=False)

    # 3) Δ_noise theo loại nhiễu (EM/F1)
    d = comparisons[comparisons.comparison == "delta_noise"]
    d.to_csv(outdir / "plot_delta_noise.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for j, m in enumerate(["em_pct_points", "f1_pct_points"]):
        v = d[d.metric == m].set_index("noise_type").reindex(noises)
        err = np.vstack([(v.delta - v.ci95_low).values, (v.ci95_high - v.delta).values])
        ax.bar(x + (j - 0.5) * 0.36, v.delta, 0.36, yerr=err, capsize=3, label=m[:2].upper())
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(noises)
    ax.set_ylabel("Δ_noise = B1 − N (percentage points)"); ax.set_xlabel("Noise type")
    ax.set_title(f"Drop caused by noise {title_tail}", fontsize=9); ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "delta_noise_by_type.png", dpi=200); plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--allow-partial", action="store_true",
                    help="vẫn xuất file khi chưa đủ 220 dòng (đánh dấu partial)")
    ap.add_argument("--error-sampling", choices=["first", "stratified"], default="first",
                    help="first: 10 ca đầu theo ID (pilot, giữ nguyên hành vi cũ); "
                         "stratified: ngẫu nhiên có seed, chia đều theo khối (dùng cho Full)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    run_dir, manifest_path = Path(a.run_dir), Path(a.manifest)
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    run_id, phase = cfg["run_id"], cfg["phase"]
    conditions = cfg.get("conditions", CONDITIONS)

    manifest = load_manifest(manifest_path)
    manifest = apply_shard(manifest, cfg.get("shard"))
    if cfg.get("n_questions") and len(manifest) != cfg["n_questions"]:
        sys.exit(f"Số câu sau khi cắt shard ({len(manifest)}) khác n_questions trong run_config ({cfg['n_questions']}).")
    raw = load_raw(run_dir / "raw_predictions.csv")
    rep = check_completeness(raw, manifest, conditions, cfg, manifest_path)
    (run_dir / "completeness_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    print(f"[{run_id}] dòng={rep['n_rows']}/{rep['n_expected_rows']} ok={rep['n_status_ok']} "
          f"trùng={len(rep['duplicates'])} thiếu={len(rep['missing'])} "
          f"hash_khớp={rep['manifest_hash_match']} -> complete={rep['complete']}")
    if not rep["complete"] and not a.allow_partial:
        sys.exit("Chưa đủ/không hợp lệ. Xem completeness_report.json (dùng --allow-partial để xuất bản partial).")

    scored = score_predictions(raw, manifest, run_id, phase)
    scored.to_csv(run_dir / "scored_predictions.csv", index=False, encoding="utf-8")

    n_q = len(manifest)
    summary = build_summary(scored, conditions, n_q, run_id, phase)
    summary.to_csv(run_dir / "summary.csv", index=False)
    comps = build_comparisons(scored, n_q, run_id, phase)
    comps.to_csv(run_dir / "comparisons.csv", index=False)
    err = build_error_analysis(scored, raw, manifest, sampling=a.error_sampling, seed=a.seed)
    write_protected(err, run_dir / "error_analysis.csv", ["error_label", "explanation"], encoding="utf-8-sig")

    # 10 mẫu để kiểm tra thủ công (seed 42, cố định)
    ok = scored[scored.status == "ok"]
    mc = ok.sample(n=min(10, len(ok)), random_state=42)[
        ["question_id", "condition_id", "references", "raw_output", "normalized_answer", "em", "f1"]
    ].assign(manual_em="", manual_f1="", note="")
    write_protected(mc, run_dir / "manual_check_sample.csv", ["manual_em", "manual_f1", "note"])

    # Bảng khớp sheet Experiment_Results
    res = summary[["condition_id", "n_valid", "em_pct", "f1_pct", "gold_retention_pct", "mean_latency_s"]].copy()
    res["trang_thai"] = np.where(summary.n_valid == summary.n_expected, "Đã chạy", "Partial")
    res.columns = ["Condition ID", f"n {phase}", "EM (%)", "F1 (%)", "Gold retention (%)", "Latency (s)", "Trạng thái"]
    res.to_csv(run_dir / "results_table.csv", index=False, encoding="utf-8-sig")

    make_plots(summary, comps, run_dir / "plots", run_id, phase)
    print(summary[["condition_id", "n_valid", "em_pct", "f1_pct", "gold_retention_pct", "mean_latency_s"]]
          .to_string(index=False))
    print(f"Đã ghi kết quả vào {run_dir}")


if __name__ == "__main__":
    main()