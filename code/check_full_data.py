"""EXP-05 (Thư) – Kiểm tra tính nhất quán dữ liệu và chất lượng nhãn cho Full Experiment (3.000 câu RAG-Bench).

Chạy từ thư mục gốc repo:
    python code/check_full_data.py --raw data/raw --out data/full_check \
        [--manifest data/manifest_full.jsonl] [--tokenizer qwen_tokenizer.json]

Không sửa dữ liệu pilot. Mọi đầu ra nằm trong --out.

Phần 1 – Nhất quán (toàn bộ 3.000 dòng, tự động):
  - 4 file raw đủ 3.000 dòng, khớp từng dòng (question, answers, golden), ctx[0] của p/c/f = golden, mỗi file có
    đúng số đoạn kỳ vọng; checksum so với RAAT benchmark_cache.
  - Không có trường rỗng; answers là list chuỗi không rỗng.
  - Trùng lặp: câu hỏi trùng (sau chuẩn hóa), đoạn noise trùng đoạn gold, các đoạn noise trùng nhau.
  - Chồng lấn với pilot: 20 câu pilot đã kiểm chứng và 20 câu pilot gốc của EXP-01.
  - Độ dài (từ, token Qwen nếu có tokenizer) của từng loại đoạn.
  - Nếu có --manifest (manifest full của Tiên): đủ 3.000 dòng, question_id/source_index duy nhất, schema giống pilot,
    và TỪNG bản ghi trùng với bản ghi dựng lại từ raw theo đúng quy tắc của data/prepare_data.py.
Phần 2 – Chất lượng nhãn tự động (toàn bộ 3.000 dòng): đáp án xuất hiện trong text của gold / relevant / irrelevant /
  counterfactual, counterfactual hoặc relevant trùng gold. auto_clean chỉ xét phần text vì run_experiment.py chỉ đưa
  trường `text` vào model; đáp án nằm trong tiêu đề được báo riêng (không ảnh hưởng Full Experiment). Dùng 2 cách chuẩn hóa: của validate_data.py (EXP-02)
  và của evaluate.py (EM) – một đoạn bị đánh dấu nếu khớp theo bất kỳ cách nào.
  Lưu ý: chuẩn hóa EXP-02 coi cả ‘ ’ “ ” – — là dấu câu (xem PUNCT trong validate_data.py).
Phần 3 – Chất lượng nhãn thủ công trên mẫu: tổng hợp 184 câu rút ngẫu nhiên (seed 42) đã đọc ở EXP-02
  (data/data_validation.csv) thành tỷ lệ lỗi kèm khoảng tin cậy Wilson 95%, theo từng khối 1.000 dòng.
"""
import argparse, csv, hashlib, json, math, re, string, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_data import norm as norm_exp02  # noqa: E402

RAAT_SHA = {  # sha256 của benchmark_cache trong repo calubkk/RAAT, commit 419e9017c48fc398422eca431e1d4f2d38d11f97
    "o.json": "9ebadc7ab82972b9202f06fab08e79a22a239faaa707707ca36fbb891b945eb4",
    "p.json": "905c1a51e76d5f35de41fc14bbdd32dc44be2bc515e529c8e07cc2519a87a923",
    "c.json": "818debb91cae5caee006f9771127924ddb4a2e88187fe72836764c88eddced46",
    "f.json": "78a43c33b551db187b80688061aef99172face65e1060a0b755472ff04e54edd"}
EXPECTED_CTX = {"o": 1, "p": 2, "c": 2, "f": 2}
ROLES = ("golden", "relevant", "irrelevant", "counterfactual")
BLOCK = {0: "0–999 (WebQ)", 1: "1000–1999 (TriviaQA)", 2: "2000–2999 (NQ)"}  # xác minh qua block_profile, xem README mục 1


def norm_em(s):  # giống code/evaluate.py
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains(text, answers):
    hits = []
    for a in answers:
        for f in (norm_exp02, norm_em):
            na, nt = f(a), f(text)
            if na and f" {na} " in f" {nt} ":
                hits.append(a); break
    return hits


def source_id(ctx):
    if "id" in ctx: return {"field": "id", "value": ctx["id"]}
    if "psg_id" in ctx: return {"field": "psg_id", "value": ctx["psg_id"]}
    return None


def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 4), round(min(1, c + h), 4))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--out", default="data/full_check")
    ap.add_argument("--manifest"); ap.add_argument("--tokenizer")
    ap.add_argument("--pilot-validated", default="data/manifest_pilot_validated.jsonl")
    ap.add_argument("--pilot-original", default="data/manifest_pilot.jsonl")
    ap.add_argument("--manual", default="data/data_validation.csv")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = {k: json.loads((Path(a.raw) / f"{k}.json").read_text(encoding="utf-8")) for k in "opcf"}
    n = len(raw["o"]); checks = {}

    # ---------- Phần 1: nhất quán ----------
    checks["raw_sha256"] = {f"{k}.json": sha256(Path(a.raw) / f"{k}.json") for k in "opcf"}
    checks["raw_matches_raat_cache"] = all(checks["raw_sha256"][k2] == RAAT_SHA[k2] for k2 in RAAT_SHA)
    checks["raw_row_counts"] = {k: len(v) for k, v in raw.items()}
    bad_align, bad_ctx_count, bad_gold0, empty = [], [], [], []
    for i in range(n):
        o = raw["o"][i]
        for k in "pcf":
            r = raw[k][i]
            if r["question"] != o["question"] or r["answers"] != o["answers"]: bad_align.append((k, i))
            if r["ctx"][0] != o["ctx"]: bad_gold0.append((k, i))
        for k in "opcf":
            c = raw[k][i]["ctx"]; m = 1 if isinstance(c, dict) else len(c)
            if m != EXPECTED_CTX[k]: bad_ctx_count.append((k, i, m))
        recs = [o["ctx"], raw["p"][i]["ctx"][1], raw["c"][i]["ctx"][1], raw["f"][i]["ctx"][1]]
        if not str(o["question"]).strip() or not o["answers"] or not all(isinstance(x, str) and x.strip() for x in o["answers"]) \
                or any(not str(r.get("text", "")).strip() for r in recs):
            empty.append(i)
    checks["alignment_mismatch"] = len(bad_align)
    checks["gold_not_ctx0"] = len(bad_gold0)
    checks["ctx_count_mismatch"] = len(bad_ctx_count)
    checks["empty_fields"] = empty

    rows = []
    for i in range(n):
        o = raw["o"][i]
        rows.append({"question_id": f"raat_test_{i:04d}", "source_index": i, "question": o["question"], "answers": o["answers"],
                     "golden": o["ctx"], "relevant": raw["p"][i]["ctx"][1], "irrelevant": raw["c"][i]["ctx"][1],
                     "counterfactual": raw["f"][i]["ctx"][1]})

    qn = Counter(norm_em(r["question"]) for r in rows)
    dup_q = sorted(r["source_index"] for r in rows if qn[norm_em(r["question"])] > 1)
    checks["duplicate_questions"] = {"n_rows": len(dup_q), "n_groups": sum(1 for v in qn.values() if v > 1), "source_indices": dup_q}

    pv = [json.loads(l) for l in open(a.pilot_validated, encoding="utf-8")]
    po = [json.loads(l) for l in open(a.pilot_original, encoding="utf-8")]
    pv_idx, po_idx = {r["source_index"] for r in pv}, {r["source_index"] for r in po}
    for r in pv:  # pilot phải trùng raw
        e = rows[r["source_index"]]
        assert all(r[k] == e[k] for k in ("question", "answers", "golden", "relevant", "irrelevant", "counterfactual")), r["question_id"]
    checks["pilot_overlap"] = {"pilot_validated_in_full": len(pv_idx), "pilot_original_in_full": len(po_idx),
                               "pilot_validated_indices": sorted(pv_idx), "pilot_original_indices": sorted(po_idx)}

    # Nhãn bộ dữ liệu của từng khối: raw không có cột dataset, nên xác minh qua đặc trưng câu hỏi.
    # WebQ: chữ thường, luôn có '?', mở đầu bằng wh-; TriviaQA: viết hoa, nhiều alias; NQ: chữ thường, không có '?'.
    def _prof(sub):
        q = [r["question"].strip() for r in sub]; na = sorted(len(r["answers"]) for r in sub)
        return {"n": len(sub), "starts_uppercase": round(sum(x[:1].isupper() for x in q) / len(q), 4),
                "ends_with_question_mark": round(sum(x.endswith("?") for x in q) / len(q), 4),
                "starts_with_wh": round(sum(x.lower().split()[0] in ("what", "who", "where", "when", "which", "how", "why", "whom", "whose")
                                            for x in q if x) / len(q), 4),
                "median_n_answers": na[len(na) // 2]}
    checks["block_profile"] = {BLOCK[b]: _prof([r for r in rows if r["source_index"] // 1000 == b]) for b in range(3)}

    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)

    # ---------- Phần 2: nhãn tự động ----------
    per_row = []
    for r in rows:
        a_ = r["answers"]; t = {k: str(r[k].get("text", "")) for k in ROLES}
        f = {
            "question_id": r["question_id"], "source_index": r["source_index"], "block": r["source_index"] // 1000,
            "in_pilot_validated": r["source_index"] in pv_idx, "in_pilot_original": r["source_index"] in po_idx,
            "duplicate_question": qn[norm_em(r["question"])] > 1,
            "gold_has_answer": bool(contains(t["golden"], a_)),
            "relevant_has_answer": bool(contains(t["relevant"], a_)),
            "irrelevant_has_answer": bool(contains(t["irrelevant"], a_)),
            "relevant_title_has_answer": bool(contains(r["relevant"].get("title", ""), a_)),
            "irrelevant_title_has_answer": bool(contains(r["irrelevant"].get("title", ""), a_)),
            "counterfactual_has_answer": bool(contains(t["counterfactual"], a_)),
            "counterfactual_equals_gold": norm_em(t["counterfactual"]) == norm_em(t["golden"]),
            "relevant_equals_gold": norm_em(t["relevant"]) == norm_em(t["golden"]),
            "irrelevant_equals_relevant": norm_em(t["irrelevant"]) == norm_em(t["relevant"]),
        }
        for k in ROLES:
            f[f"{k}_words"] = len(t[k].split())
            if tok: f[f"{k}_qwen_tokens"] = len(tok.encode(t[k]).ids)
        f["auto_clean"] = (f["gold_has_answer"] and not f["relevant_has_answer"] and not f["irrelevant_has_answer"]
                           and not f["counterfactual_has_answer"] and not f["counterfactual_equals_gold"]
                           and not f["relevant_equals_gold"] and not f["irrelevant_equals_relevant"]
                           and r["source_index"] not in set(empty))
        per_row.append(f)

    with open(out / "full_auto_checks.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_row[0].keys())); w.writeheader(); w.writerows(per_row)
    clean = [f["question_id"] for f in per_row if f["auto_clean"]]
    (out / "auto_clean_ids.txt").write_text("\n".join(clean) + "\n", encoding="utf-8")

    flags = ["gold_has_answer", "relevant_has_answer", "irrelevant_has_answer", "relevant_title_has_answer",
             "irrelevant_title_has_answer", "counterfactual_has_answer",
             "counterfactual_equals_gold", "relevant_equals_gold", "irrelevant_equals_relevant", "duplicate_question", "auto_clean"]
    auto = {"n": n, "overall": {}, "by_block": {}}
    for fl in flags:
        k = sum(f[fl] for f in per_row); auto["overall"][fl] = {"count": k, "rate": round(k / n, 4)}
    for b in range(3):
        sub = [f for f in per_row if f["block"] == b]
        auto["by_block"][BLOCK[b]] = {fl: {"count": sum(f[fl] for f in sub), "rate": round(sum(f[fl] for f in sub) / len(sub), 4)} for fl in flags}
    auto["gold_missing_answer_indices"] = [f["source_index"] for f in per_row if not f["gold_has_answer"]]
    lens = {}
    for k in ROLES:
        for unit in ("words", "qwen_tokens"):
            key = f"{k}_{unit}"
            if key in per_row[0]:
                v = sorted(f[key] for f in per_row)
                lens[key] = {"min": v[0], "median": v[len(v) // 2], "p99": v[int(len(v) * 0.99)], "max": v[-1]}
    auto["lengths"] = lens

    # ---------- Phần 3: nhãn thủ công trên mẫu ----------
    man = list(csv.DictReader(open(a.manual, encoding="utf-8-sig")))
    FL = ("gold_ok", "answers_ok", "relevant_ok", "irrelevant_ok", "counterfactual_ok")
    read = [m for m in man if m["gold_ok"] != ""]
    sample = {"n_reviewed": len(man), "n_auto_rejected": len(man) - len(read), "n_read_manually": len(read),
              "sampling": "184 câu đầu của chuỗi rút random.Random(42).sample(range(3000), 200), duyệt ở EXP-02 tới khi đủ 20 PASS",
              "pass": {"count": sum(m["status"] == "PASS" for m in man), "n": len(man)},
              "flag_fail_among_manually_read": {}, "pass_by_block": {}}
    k = sample["pass"]["count"]; sample["pass"].update(rate=round(k / len(man), 4), wilson95=wilson(k, len(man)))
    for fl in FL:
        kf = sum(m[fl] == "FALSE" for m in read)
        sample["flag_fail_among_manually_read"][fl] = {"count": kf, "n": len(read), "rate": round(kf / len(read), 4), "wilson95": wilson(kf, len(read))}
    for b in range(3):
        sub = [m for m in man if int(m["source_index"]) // 1000 == b]; kp = sum(m["status"] == "PASS" for m in sub)
        sample["pass_by_block"][BLOCK[b]] = {"pass": kp, "n": len(sub), "rate": round(kp / len(sub), 4), "wilson95": wilson(kp, len(sub))}
    # đối chiếu: auto_clean (phần 2) so với kết luận thủ công trên cùng mẫu
    ac = {f["question_id"]: f["auto_clean"] for f in per_row}
    sample["auto_clean_vs_manual"] = {
        "auto_clean_and_PASS": sum(ac[m["question_id"]] and m["status"] == "PASS" for m in man),
        "auto_clean_but_FAIL": sum(ac[m["question_id"]] and m["status"] == "FAIL" for m in man),
        "not_auto_clean_but_PASS": sum((not ac[m["question_id"]]) and m["status"] == "PASS" for m in man),
        "not_auto_clean_and_FAIL": sum((not ac[m["question_id"]]) and m["status"] == "FAIL" for m in man)}

    # ---------- Manifest full của Tiên (nếu có) ----------
    mf = {"provided": bool(a.manifest)}
    if a.manifest:
        mrows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
        keys_pilot = list(po[0].keys())
        ids = [r.get("question_id") for r in mrows]; si = [r.get("source_index") for r in mrows]
        mismatch = []
        for r in mrows:
            i = r.get("source_index")
            if not isinstance(i, int) or not 0 <= i < n: mismatch.append((r.get("question_id"), "source_index")); continue
            e = rows[i]
            for kk in ("question", "answers", "golden", "relevant", "irrelevant", "counterfactual"):
                if r.get(kk) != e[kk]: mismatch.append((r.get("question_id"), kk))
            if r.get("question_id") != e["question_id"]: mismatch.append((r.get("question_id"), "question_id"))
            exp_src = {k2: source_id(e[k2]) for k2 in ROLES}
            if "source_ids" in r and r["source_ids"] != exp_src: mismatch.append((r.get("question_id"), "source_ids"))
        mf.update(path=a.manifest, sha256=sha256(a.manifest), n_rows=len(mrows),
                  duplicate_question_ids=len(ids) - len(set(ids)), duplicate_source_index=len(si) - len(set(si)),
                  missing_source_index=sorted(set(range(n)) - set(si))[:50],
                  schema_same_as_pilot=all(list(r.keys()) == keys_pilot for r in mrows),
                  extra_or_missing_keys=sorted({k2 for r in mrows for k2 in set(r) ^ set(keys_pilot)}),
                  field_mismatches=len(mismatch), mismatch_examples=mismatch[:20])

    report = {"part1_consistency": checks, "part2_auto_labels": auto, "part3_manual_sample": sample, "full_manifest_check": mf}
    (out / "full_check_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"alignment_mismatch": checks["alignment_mismatch"], "gold_not_ctx0": checks["gold_not_ctx0"],
                      "ctx_count_mismatch": checks["ctx_count_mismatch"], "empty": len(empty),
                      "dup_questions": checks["duplicate_questions"]["n_rows"],
                      "auto": {k2: v["count"] for k2, v in auto["overall"].items()},
                      "manual_pass": sample["pass"], "auto_vs_manual": sample["auto_clean_vs_manual"], "manifest": mf.get("n_rows")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
