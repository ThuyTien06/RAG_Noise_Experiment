"""EXP-05 – Đọc tay mẫu 20 câu (random.Random(42).sample) trong số các câu mà gold không chứa đúng chuỗi đáp án.
Chạy sau check_full_data.py:  python code/gold_missing_review.py --out data/full_check
Phân loại:  surface_form = gold vẫn trả lời đúng, chỉ khác cách viết (dấu, số nhiều, tính từ quốc tịch…);
            label_defect = gold không trả lời câu hỏi, hoặc answers sai/vô nghĩa.
Người đọc: Claude (soát hỗ trợ Thư) – chờ Thư duyệt."""
import argparse, csv, json, math, random
from pathlib import Path

R = {
 139: ("label_defect", "gold nói về Taylor Hawkins (Foo Fighters), không phải Corey Taylor; answers lẫn 'Drum'"),
 141: ("label_defect", "gold nói về Greg Morris, không nhắc Mark Harmon"),
 560: ("label_defect", "answers 'us' vô nghĩa; gold không nêu kênh phát sóng"),
 583: ("label_defect", "gold là lịch sử 1776–1789, không nêu kiểu chính thể"),
 637: ("label_defect", "answers 'eg' vô nghĩa; câu hỏi mang tính ý kiến"),
 641: ("surface_form", "gold nêu 'Israeli government' và PLO; khác cách viết với 'Israel', 'Palestinian people'"),
 688: ("label_defect", "gold không nói Lauren Conrad học ngành gì"),
 867: ("label_defect", "gold nói về chủ nghĩa bảo thủ, không nêu kiểu chính thể"),
 900: ("surface_form", "gold 'Honshū' (có dấu) – answers 'Honshu'"),
 910: ("surface_form", "gold 'West African empire' – answers 'West Africa'"),
 941: ("surface_form", "gold nêu 'The Tiger' và 'The Cub' – answers 'The Tiger and the Cub'"),
 1100: ("label_defect", "answers là alias của 'Glass (material)'; gold nói về Snap Spectacles, không phải Google Glass"),
 1734: ("surface_form", "gold 'a Colombian player' – answers 'Colombia'"),
 2043: ("label_defect", "gold nói về La bohème; không có Tosca"),
 2348: ("label_defect", "gold không nêu số phòng chiếu"),
 2515: ("surface_form", "gold 'Cadillacs' (số nhiều) – answers 'Cadillac'"),
 2516: ("surface_form", "gold 'Longlines' (số nhiều) – answers 'Longline'"),
 2571: ("label_defect", "answers '5' sai; gold nêu thành tích tối thiểu .500 (6–6)"),
 2943: ("label_defect", "gold nói về Quốc hội khóa 114 (2015–2017), không phải 2012"),
 2964: ("label_defect", "gold chỉ nói về DVD, không nêu tổng số mùa"),
}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(max(0, c-h), 4), round(min(1, c+h), 4)]

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/full_check"); ap.add_argument("--raw", default="data/raw")
a = ap.parse_args(); out = Path(a.out)
rep = json.loads((out / "full_check_report.json").read_text(encoding="utf-8"))
miss = rep["part2_auto_labels"]["gold_missing_answer_indices"]
sample = sorted(random.Random(42).sample(miss, 20))
assert sample == sorted(R), "mẫu không khớp danh sách đã đọc"
o = json.loads((Path(a.raw) / "o.json").read_text(encoding="utf-8"))
with open(out / "gold_missing_review.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh); w.writerow(["question_id", "source_index", "question", "answers", "class", "reason", "reviewer"])
    for i in sample:
        w.writerow([f"raat_test_{i:04d}", i, o[i]["question"], " | ".join(o[i]["answers"]), R[i][0], R[i][1], "Claude (soát hỗ trợ Thư) – chờ Thư duyệt"])
k = sum(v[0] == "label_defect" for v in R.values())
summ = {"population": len(miss), "sample": 20, "label_defect": k, "surface_form": 20 - k,
        "defect_rate": k / 20, "wilson95": wilson(k, 20), "estimated_defects_in_population": [round(x * len(miss)) for x in wilson(k, 20)]}
(out / "gold_missing_review_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, ensure_ascii=False))
