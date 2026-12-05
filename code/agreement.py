"""EXP-02 – đồng thuận giữa 2 người gắn nhãn (kiểm tra mù), tính trên nhãn TRƯỚC khi thống nhất.
Chạy: python code/agreement.py --dir data/second_annotator
Vòng 1: 40 mẫu (20 PASS + 20 FAIL đã đọc tay của bản trước, chọn seed 7, xáo seed 11); người soát 2 dùng mã S01..S40."""
import argparse, json
from pathlib import Path
FL = ("gold_ok", "answers_ok", "relevant_ok", "irrelevant_ok", "counterfactual_ok")

def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return po, ((po - pe) / (1 - pe) if pe < 1 else None)

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args(); d = Path(a.dir)
m1 = json.load(open(d / "annotator1_round1_before_adjudication.json", encoding="utf-8"))
sel = json.load(open(d / "selection_round1.json")); m2 = json.load(open(d / "annotator2_round1.json", encoding="utf-8"))
res, dis = {}, []
for f in FL + ("PASS",):
    x = [all(m1[q][k] for k in FL) if f == "PASS" else m1[q][f] for q in sel]
    y = [all(m2[f"S{i:02d}"][k] for k in FL) if f == "PASS" else m2[f"S{i:02d}"][f] for i in range(1, len(sel) + 1)]
    po, k = kappa(x, y); res[f] = {"agreement": round(po, 3), "cohen_kappa": None if k is None else round(k, 3)}
for i, q in enumerate(sel, 1):
    dd = [k for k in FL if m1[q][k] != m2[f"S{i:02d}"][k]]
    if dd: dis.append({"sample": f"S{i:02d}", "question_id": q, "flags": dd, "annotator2_reason": m2[f"S{i:02d}"].get("reason", "")})
out = {"round": 1, "n": len(sel), "per_flag": res, "n_samples_with_flag_disagreement": len(dis), "disagreements": dis}
(d / "agreement_round1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
