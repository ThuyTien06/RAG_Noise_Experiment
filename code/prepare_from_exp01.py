"""EXP-02 (v2) – dựng danh sách ứng viên theo đúng schema và cách chọn mẫu của EXP-01 (repo Tiên).

Chạy:  python code/prepare_from_exp01.py --exp01 <repo>/data --out data
- Đọc raw/{o,p,c,f}.json trong thư mục EXP-01 (cùng checksum với RAAT benchmark_cache).
- Tạo bản ghi đúng schema của data/prepare_data.py (EXP-01) cho mọi câu.
- Thứ tự duyệt = chuỗi rút random.Random(42).sample(range(3000), 200):
  20 câu đầu của chuỗi này chính là 20 câu pilot của EXP-01; câu thứ 21 trở đi là ứng viên thay thế.
- Kiểm tra 20 bản ghi dựng lại khớp từng trường với manifest_pilot.jsonl của EXP-01.
"""
import argparse, json, random
from pathlib import Path

def source_id(ctx):
    if "id" in ctx: return {"field": "id", "value": ctx["id"]}
    if "psg_id" in ctx: return {"field": "psg_id", "value": ctx["psg_id"]}
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp01", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); src, out = Path(a.exp01), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    o, p, c, f = (json.loads((src / "raw" / f"{k}.json").read_text(encoding="utf-8")) for k in "opcf")
    draw = random.Random(42).sample(range(len(o)), 200)
    pilot_sorted = sorted(draw[:20])
    rank_of = {i: r for r, i in enumerate(pilot_sorted, start=1)}
    rows = []
    for i in range(len(o)):
        g, rel, irr, cf = o[i]["ctx"], p[i]["ctx"][1], c[i]["ctx"][1], f[i]["ctx"][1]
        rec = {"question_id": f"raat_test_{i:04d}", "source_index": i, "pilot_rank": rank_of.get(i),
               "question": o[i]["question"], "answers": o[i]["answers"],
               "golden": g, "relevant": rel, "irrelevant": irr, "counterfactual": cf,
               "source_ids": {"golden": source_id(g), "relevant": source_id(rel), "irrelevant": source_id(irr), "counterfactual": source_id(cf)}}
        rows.append(rec)
    # Đối chiếu với manifest EXP-01
    exp = [json.loads(l) for l in open(src / "manifest_pilot.jsonl", encoding="utf-8")]
    assert [e["source_index"] for e in exp] == pilot_sorted, "Danh sách 20 câu không khớp EXP-01"
    for e in exp:
        assert e == rows[e["source_index"]], f"Bản ghi {e['question_id']} không khớp EXP-01"
    with open(out / "candidates_all.jsonl", "w", encoding="utf-8") as fh:
        for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "pilot_order.json").write_text(json.dumps({"seed": 42, "rule": "random.Random(42).sample(range(3000), 200), thứ tự rút", "order": [f"raat_test_{i:04d}" for i in draw]}, indent=1))
    print("OK – 20 bản ghi khớp EXP-01; thứ tự duyệt:", [f"{i:04d}" for i in draw[:30]])

if __name__ == "__main__": main()
