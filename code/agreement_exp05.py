"""EXP-05 – kiểm tra chéo mù phần nhãn thủ công chưa có người thứ hai.
Trong 137 câu đọc tay của mẫu 184 (EXP-02), 57 câu đã có người gắn nhãn 2 (vòng 1–4 của EXP-02).
80 câu còn lại (đều FAIL) được xáo (seed 9), chia đôi A/B, mỗi nửa giao cho một người gắn nhãn mù độc lập.
Đồng thuận tính trên nhãn người 1 trong data/data_validation.csv (không sửa file này, không đổi pilot).
Chạy: python code/agreement_exp05.py --manual data/data_validation.csv --dir data/full_check/second_annotator_exp05
"""
import argparse, csv, json
from pathlib import Path

FL = ("gold_ok", "answers_ok", "relevant_ok", "irrelevant_ok", "counterfactual_ok")


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return round(po, 3), (round((po - pe) / (1 - pe), 3) if pe < 1 else None)


def b(v):
    return str(v).strip().upper() == "TRUE"


ap = argparse.ArgumentParser(); ap.add_argument("--manual", required=True); ap.add_argument("--dir", required=True)
a = ap.parse_args(); d = Path(a.dir)
man = {r["question_id"]: r for r in csv.DictReader(open(a.manual, encoding="utf-8-sig"))}
pairs = []  # (question_id, mã mẫu, nhãn người 1, nhãn người 2)
for part in ("A", "B"):
    sel = json.load(open(d / f"selection_{part}.json"))
    lab = json.load(open(d / f"annotator2_{part}.json", encoding="utf-8"))
    assert len(lab) == len(sel), part
    for i, q in enumerate(sel, 1):
        code = f"{part}{i:02d}"
        pairs.append((q, code, {k: b(man[q][k]) for k in FL}, {k: bool(lab[code][k]) for k in FL}, lab[code].get("reason", "")))

res = {}
for f in FL + ("PASS",):
    x = [all(p[2].values()) if f == "PASS" else p[2][f] for p in pairs]
    y = [all(p[3].values()) if f == "PASS" else p[3][f] for p in pairs]
    po, k = kappa(x, y)
    res[f] = {"agreement": po, "cohen_kappa": k, "annotator1_true": sum(x), "annotator2_true": sum(y)}
dis = [{"sample": c, "question_id": q, "flags": [k for k in FL if l1[k] != l2[k]],
        "annotator1": l1, "annotator2": l2, "annotator2_reason": r}
       for q, c, l1, l2, r in pairs if l1 != l2]
out = {"n": len(pairs), "note": "80 câu đọc tay chưa có người 2; nhãn người 1 lấy từ data_validation.csv (không sửa)",
       "per_flag": res, "n_samples_with_flag_disagreement": len(dis),
       "pass_disagreements": [x["question_id"] for x in dis if all(x["annotator1"].values()) != all(x["annotator2"].values())],
       "disagreements": dis}
(d / "agreement_exp05.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1)); print("PASS disagreements:", out["pass_disagreements"])

# ---- Tỷ lệ lỗi từng cờ trên toàn bộ 137 câu đọc tay, gộp mọi nhãn người 2 (vòng 1–4 EXP-02 + A/B) ----
import math


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


sec = Path(a.manual).parent / "second_annotator"
a2 = {}  # question_id -> nhãn người 2
for k, pre in ((1, "S"), (2, "T"), (3, "U"), (4, "V")):
    sel = json.load(open(sec / f"selection_round{k}.json")); lab = json.load(open(sec / f"annotator2_round{k}.json", encoding="utf-8"))
    for i, q in enumerate(sel, 1):
        a2[q] = {f: bool(lab[f"{pre}{i:02d}"][f]) for f in FL}
for q, c, l1, l2, r in pairs:
    a2[q] = l2
read = [q for q, r in man.items() if r["gold_ok"].strip() != ""]
assert len(read) == 137 and all(q in a2 for q in read), (len(read), sum(q in a2 for q in read))
n = len(read); rates = {}
for f in FL:
    k1 = sum(not b(man[q][f]) for q in read); k2 = sum(not a2[q][f] for q in read)
    kb = sum(not b(man[q][f]) and not a2[q][f] for q in read); ke = sum(not b(man[q][f]) or not a2[q][f] for q in read)
    po, kap = kappa([b(man[q][f]) for q in read], [a2[q][f] for q in read])
    rates[f] = {"annotator1_fail": k1, "annotator2_fail": k2, "both_fail": kb, "either_fail": ke,
                "range_rate": [round(kb / n, 4), round(ke / n, 4)], "wilson95_both": wilson(kb, n), "wilson95_either": wilson(ke, n),
                "agreement_137": po, "kappa_137": kap}
pass1 = [all(b(man[q][f]) for f in FL) for q in read]; pass2 = [all(a2[q].values()) for q in read]
summary = {"n_read": n, "pass_agreement_137": kappa(pass1, pass2), "pass_annotator1": sum(pass1), "pass_annotator2": sum(pass2),
           "note": "Nhãn người 1 cho vòng 1 là nhãn SAU thống nhất (data_validation.csv); kappa vòng 1 trước thống nhất xem agreement_round1.json (PASS 0,65).",
           "flag_fail_rates_137": rates}
(d / "flag_rates_137.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
