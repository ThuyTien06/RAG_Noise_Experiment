"""EXP-02 – Kiểm chứng nhãn gold/noise cho bộ pilot của EXP-01.

Chạy (sau code/prepare_from_exp01.py và code/build_manual_review.py):
    python code/validate_data.py --data data --tokenizer qwen_tokenizer.json

Quy trình (không dùng output của generator):
  1. Duyệt question_id theo thứ tự rút random.Random(42).sample(range(3000), 200) trong data/pilot_order.json
     (20 câu đầu = 20 câu pilot của EXP-01).
  2. Kiểm tra tự động từng mẫu (khớp chuỗi đáp án đã chuẩn hóa, trùng gold, rỗng...).
  3. Ghép kết quả đọc thủ công trong data/manual_review.json (mỗi mẫu một mục, có trích dẫn bằng chứng).
  4. Mẫu PASS khi mọi kiểm tra tự động và thủ công đều đạt. Mẫu FAIL được ghi lại và thay bằng
     ứng viên kế tiếp trong thứ tự rút (không chọn theo kết quả), cho tới khi đủ 20 PASS.
Đầu ra: data/data_validation.csv, data/manifest_pilot_validated.jsonl, data/validation_summary.json
"""
import argparse
import csv
import hashlib
import json
import re
import statistics
import string
from pathlib import Path

N_PILOT = 20
PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}
STOP = set("""a an the of in on at to for from by with and or is are was were be been who what when where which
why how did does do whom whose that this these those it its as into than then there their his her he she they
you we i me my our your has have had not no yes all any each most many much more one two first last name""".split())


def norm(s):
    s = s.lower()
    s = "".join(ch if ch not in PUNCT else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains_answer(text, answers):
    t = f" {norm(text)} "
    return [a for a in answers if norm(a) and f" {norm(a)} " in t]


def content_words(s):
    return {w for w in norm(s).split() if w not in STOP and len(w) > 2}


def partial_answer_tokens(text, answers):
    """Từ nội dung (>3 ký tự, không phải stopword) của đáp án xuất hiện trong passage – chỉ để cảnh báo, đọc thủ công quyết định."""
    t = set(norm(text).split())
    toks = {w for a in answers for w in norm(a).split() if len(w) > 3 and w not in STOP}
    return sorted(toks & t)


def auto_checks(r):
    a = r["answers"]
    g, rel, irr, cf = (r[k]["text"] for k in ("golden", "relevant", "irrelevant", "counterfactual"))
    q = content_words(r["question"])
    out = {
        "answers_ok_auto": bool(a) and all(x.strip() for x in a),
        "gold_contains_answer": contains_answer(g, a),
        "relevant_contains_answer": contains_answer(rel, a),
        "irrelevant_contains_answer": contains_answer(irr, a),
        "counterfactual_contains_answer": contains_answer(cf, a),
        "counterfactual_equals_gold": norm(cf) == norm(g),
        "q_overlap_gold": len(q & content_words(g)),
        "q_overlap_relevant": len(q & content_words(rel)),
        "q_overlap_irrelevant": len(q & content_words(irr)),
        "q_overlap_counterfactual": len(q & content_words(cf)),
        "relevant_partial": partial_answer_tokens(rel, a),
        "irrelevant_partial": partial_answer_tokens(irr, a),
        "counterfactual_partial": partial_answer_tokens(cf, a),
        "empty_field": any(not x.strip() for x in (r["question"], g, rel, irr, cf)),
        "relevant_title_contains_answer": contains_answer(r["relevant"].get("title", ""), a),
        "irrelevant_title_contains_answer": contains_answer(r["irrelevant"].get("title", ""), a),
    }
    fails = []
    if not out["answers_ok_auto"] or out["empty_field"]:
        fails.append("trường bắt buộc rỗng")
    if out["relevant_contains_answer"]:
        fails.append("relevant chứa đáp án")
    if out["relevant_title_contains_answer"]:
        fails.append("tiêu đề relevant chứa đáp án")
    if out["irrelevant_contains_answer"] or out["irrelevant_title_contains_answer"]:
        fails.append("irrelevant chứa đáp án")
    if out["counterfactual_contains_answer"]:
        fails.append("counterfactual vẫn chứa đáp án đúng")
    if out["counterfactual_equals_gold"]:
        fails.append("counterfactual trùng gold")
    out["auto_fail_reasons"] = fails
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json của Qwen2.5-3B-Instruct (tùy chọn)")
    ap.add_argument("--auto-only", action="store_true", help="chỉ in kiểm tra tự động cho 40 ứng viên đầu")
    args = ap.parse_args()
    d = Path(args.data)
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in open(d / "candidates_all.jsonl", encoding="utf-8")}
    order = json.loads((d / "pilot_order.json").read_text())["order"]
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)

    if args.auto_only:
        for qid in order[:40]:
            print(qid, json.dumps(auto_checks(rows[qid]), ensure_ascii=False))
        return

    manual = json.loads((d / "manual_review.json").read_text(encoding="utf-8"))
    records, passed = [], []
    original = order[:N_PILOT]
    pos = 0
    while len(passed) < N_PILOT:
        qid = order[pos]
        pos += 1
        r = rows[qid]
        auto = auto_checks(r)
        m = manual.get(qid)
        if m is None:
            raise SystemExit(f"Thiếu kết quả đọc thủ công cho {qid} – cần review trước khi chạy tiếp")
        # True/False = đã kiểm; None = không kiểm thủ công (mẫu đã bị loại vì lỗi tự động)
        checks = {k: m.get(k) for k in ("gold_ok", "answers_ok", "irrelevant_ok", "relevant_ok", "counterfactual_ok")}
        reasons = list(auto["auto_fail_reasons"]) + [x for x in m.get("fail_reasons", []) if x not in auto["auto_fail_reasons"]]
        ok = all(v is True for v in checks.values()) and not auto["auto_fail_reasons"]
        if ok:
            passed.append(qid)
        lengths = {}
        for k in ("golden", "relevant", "irrelevant", "counterfactual"):
            text = r[k]["text"]
            lengths[f"{k}_words"] = len(text.split())
            if tok:
                lengths[f"{k}_qwen_tokens"] = len(tok.encode(text).ids)
        replaced = qid in original and not ok
        records.append({
            "question_id": qid,
            **{k: ("" if v is None else ("TRUE" if v else "FALSE")) for k, v in checks.items()},
            "evidence_excerpt": m.get("evidence_excerpt", ""),
            "status": "PASS" if ok else "FAIL",
            "reason": "; ".join(reasons),
            "action": "giữ" if ok else ("loại, thay bằng câu rút kế tiếp đạt PASS (pilot_order)" if qid in original else "loại (ứng viên thay thế không đạt)"),
            "replacement_id": "",
            "reviewer": m.get("reviewer", ""),
            "source_index": r["source_index"], "draw_rank": pos, "in_exp01_pilot": qid in original,
            "question": r["question"], "answers": " | ".join(r["answers"]),
            "gold_answer_match": " | ".join(auto["gold_contains_answer"]),
            "relevant_contains_answer": " | ".join(auto["relevant_contains_answer"] + auto["relevant_title_contains_answer"]),
            "irrelevant_contains_answer": " | ".join(auto["irrelevant_contains_answer"]),
            "counterfactual_contains_answer": " | ".join(auto["counterfactual_contains_answer"]),
            "cf_competing_answer": m.get("cf_competing_answer", ""),
            "notes": m.get("notes", ""),
            **lengths,
        })
    # Ghi replacement_id cho mẫu bị loại thuộc 20 ban đầu
    extra = [q for q in passed if q not in original]
    failed_orig = [rec for rec in records if rec["in_exp01_pilot"] and rec["status"] == "FAIL"]
    for rec, rep in zip(failed_orig, extra):
        rec["replacement_id"] = rep

    with open(d / "data_validation.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    # Manifest giữ nguyên schema EXP-01; sắp theo source_index và đánh lại pilot_rank 1..20 như EXP-01
    final = sorted(passed, key=lambda q: rows[q]["source_index"])
    lines = [json.dumps({**rows[q], "pilot_rank": i}, ensure_ascii=False) for i, q in enumerate(final, start=1)]
    content = "\n".join(lines) + "\n"
    (d / "manifest_pilot_validated.jsonl").write_text(content, encoding="utf-8")
    ok_recs = [x for x in records if x["status"] == "PASS"]
    def stat(key):
        v = [x[key] for x in ok_recs if key in x]
        return {"min": min(v), "median": statistics.median(v), "max": max(v)} if v else None
    summary = {
        "manifest_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "n_pass": len(passed), "n_reviewed": len(records),
        "n_fail": sum(x["status"] == "FAIL" for x in records),
        "pass_ids_in_draw_order": passed,
        "manifest_order": final,
        "pilot_source_indices_validated": sorted(rows[q]["source_index"] for q in passed),
        "reviewed_source_indices": sorted(rows[x["question_id"]]["source_index"] for x in records),
        "kept_from_exp01": [q for q in original if q in passed],
        "replaced_from_exp01": {rec["question_id"]: rec["replacement_id"] for rec in failed_orig},
        "original_20": original,
        "n_auto_fail": sum(bool(auto_checks(rows[x["question_id"]])["auto_fail_reasons"]) for x in records),
        "length_stats_pass": {k: stat(k) for k in records[0] if k.endswith("_words") or k.endswith("_tokens")},
        "tokenizer": "Qwen/Qwen2.5-3B-Instruct tokenizer.json (rev aa8e72537993ba99e69dfaafa59ed015b17504d1)" if tok else None,
    }
    (d / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_pass", "n_reviewed", "n_fail", "manifest_sha256")}, indent=1))


if __name__ == "__main__":
    main()
