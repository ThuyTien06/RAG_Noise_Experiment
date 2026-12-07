"""EXP-05 – so nhãn người thật với hai phiên Claude trên 100 câu của human_review_100.xlsx.
Chạy: python code/compare_human.py --dir data/full_check/human_review [--second human_review_100_nguoi2.xlsx]
Ghi kết quả vào <dir>/human_agreement.json.
"""
import argparse, csv, json, math
from pathlib import Path
from openpyxl import load_workbook

FL = ("gold_ok", "answers_ok", "relevant_ok", "irrelevant_ok", "counterfactual_ok")


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return {"n": n, "agreement": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def read_xlsx(path, skip=0):
    ws = load_workbook(path, data_only=True)["gan_nhan"]; head = [c.value for c in ws[1]]; out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(head, r))
        if d["stt"] is not None and int(d["stt"]) <= skip:
            continue  # dòng hiệu chuẩn: đã trao đổi quy tắc với Claude, không còn mù
        v = [str(d[f]).strip().upper() if d[f] is not None else "" for f in FL]
        if all(x in ("TRUE", "FALSE") for x in v):
            out[d["question_id"]] = {f: x == "TRUE" for f, x in zip(FL, v)}
    return out


ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--second")
ap.add_argument("--calibration", type=int, default=5, help="bỏ qua các dòng stt <= giá trị này (dòng hiệu chuẩn)")
a = ap.parse_args()
d = Path(a.dir); hum = read_xlsx(d / "human_review_100.xlsx", a.calibration)
man = {r["question_id"]: r for r in csv.DictReader(open("data/data_validation.csv", encoding="utf-8-sig"))}
c1 = {q: {f: man[q][f].strip().upper() == "TRUE" for f in FL} for q in hum}
c2 = {}
sec = Path("data/second_annotator")
for k, pre in ((1, "S"), (2, "T"), (3, "U"), (4, "V")):
    sel = json.load(open(sec / f"selection_round{k}.json")); lab = json.load(open(sec / f"annotator2_round{k}.json", encoding="utf-8"))
    for i, q in enumerate(sel, 1): c2[q] = {f: bool(lab[f"{pre}{i:02d}"][f]) for f in FL}
e5 = Path("data/full_check/second_annotator_exp05")
for p in "AB":
    sel = json.load(open(e5 / f"selection_{p}.json")); lab = json.load(open(e5 / f"annotator2_{p}.json", encoding="utf-8"))
    for i, q in enumerate(sel, 1): c2[q] = {f: bool(lab[f"{p}{i:02d}"][f]) for f in FL}
qs = sorted(hum); n = len(qs); res = {"n_labelled_by_human": n, "calibration_rows_excluded": a.calibration, "flags": {}}
for f in FL + ("PASS",):
    g = (lambda L, q: all(L[q].values())) if f == "PASS" else (lambda L, q, f=f: L[q][f])
    h = [g(hum, q) for q in qs]; x1 = [g(c1, q) for q in qs]; x2 = [g(c2, q) for q in qs]
    k = sum(not v for v in h)
    dis = [q for q, a1, a2 in zip(qs, x1, x2) if a1 != a2]
    res["flags"][f] = {"human_fail": k, "human_fail_rate": round(k / n, 4), "wilson95": wilson(k, n),
                       "human_vs_claude1": kappa(h, x1), "human_vs_claude2": kappa(h, x2), "claude1_vs_claude2": kappa(x1, x2),
                       "claude_disagreements": len(dis),
                       "human_sides_with_claude2": sum(hum[q] == c2[q] if f == "PASS" else g(hum, q) == g(c2, q) for q in dis)}
if a.second:
    h2 = read_xlsx(Path(a.second), a.calibration); common = sorted(set(h2) & set(hum))
    res["human1_vs_human2"] = {f: kappa([hum[q][f] for q in common], [h2[q][f] for q in common]) for f in FL}
(d / "human_agreement.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
