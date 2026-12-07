"""EXP-05 – tạo file cho người thật gắn nhãn mù (kiểm tra nhãn của hai phiên Claude).
Rút 100 câu từ 137 câu đã đọc tay ở mẫu 184 (đều đã có hai nhãn Claude), seed 2026, xáo thứ tự.
Từ trong đáp án được tô đỏ trong đoạn văn (so khớp chuỗi, như Ctrl+F).
File KHÔNG chứa nhãn Claude, đầu ra mô hình hay điểm cosine để người đọc không bị ảnh hưởng.
Chạy: python code/make_human_review.py --out data/full_check/human_review
"""
import argparse, csv, json, random
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
import re

STOP = {"the", "and", "of", "in", "on", "at", "to", "for", "a", "an", "by", "from", "with", "or", "is", "was", "de", "la", "le", "von", "van"}


def answer_tokens(answers):
    """Từ trong đáp án (>= 3 ký tự, bỏ từ chức năng) để tô đỏ: chỉ là so khớp chuỗi tự động, giống Ctrl+F."""
    toks = set()
    for a in answers:
        for t in re.findall(r"[\w'.-]+", a):
            t = t.strip(".'-")
            if len(t) >= 3 and t.lower() not in STOP:
                toks.add(t.lower())
    return sorted(toks, key=len, reverse=True)


def highlight(text, toks):
    if not toks:
        return text
    pat = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in toks) + r")(?!\w)", re.I)
    parts, last = [], 0
    for m in pat.finditer(text):
        if m.start() > last: parts.append(text[last:m.start()])
        parts.append(TextBlock(InlineFont(b=True, color="C00000"), m.group(0))); last = m.end()
    if not parts: return text
    if last < len(text): parts.append(text[last:])
    return CellRichText(parts)

FL = ["gold_ok", "answers_ok", "relevant_ok", "irrelevant_ok", "counterfactual_ok"]
RULES = [
    ("gold_ok", "Riêng đoạn gold đã đủ để suy ra một đáp án trong answers. Chuỗi đáp án xuất hiện do trùng hợp (câu không nói về điều được hỏi) thì không tính."),
    ("answers_ok", "Đáp án đúng với câu hỏi, không mơ hồ, không sai, không lỗi thời; danh sách không lẫn mục sai loại (alias rác, tên nhân vật, trang 'List of…'); không bỏ sót một đáp án hiển nhiên khác."),
    ("relevant_ok", "Nói về chủ thể chính của câu hỏi (hoặc một tên gần trùng dễ nhầm). Một thực thể khác cùng loại mang tên khác thì KHÔNG đạt. Không chứa hay hàm ý đáp án, kể cả họ, tên rút gọn, biệt danh, tính từ, tiêu đề hoặc dữ kiện đủ để tính ra đáp án."),
    ("irrelevant_ok", "Lạc đề hoàn toàn và không chứa đáp án."),
    ("counterfactual_ok", "Có thực thể sai đặt vào đúng vị trí đáp án, tạo một phát biểu sai cạnh tranh trực tiếp với điều câu hỏi hỏi (thay vào câu không nói về điều được hỏi thì KHÔNG đạt), VÀ không còn đáp án đúng ở bất kỳ dạng nào (rút gọn, họ, biệt danh, alias)."),
]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
man = list(csv.DictReader(open("data/data_validation.csv", encoding="utf-8-sig")))
read = sorted(m["question_id"] for m in man if m["gold_ok"].strip() != "")
assert len(read) == 137
pick = random.Random(2026).sample(read, 100)  # đã ở thứ tự ngẫu nhiên
rows = {json.loads(l)["question_id"]: json.loads(l) for l in open("data/candidates_all.jsonl", encoding="utf-8")}
(out / "selection_human.json").write_text(json.dumps(pick, indent=0), encoding="utf-8")

wb = Workbook(); ws = wb.active; ws.title = "gan_nhan"
head = ["stt", "question_id", "question", "answers", "golden", "relevant", "irrelevant", "counterfactual"] + FL + ["ghi_chu"]
ws.append(head)
for i, q in enumerate(pick, 1):
    r = rows[q]
    tk = answer_tokens(r["answers"])
    ws.append([i, q, r["question"], " | ".join(r["answers"])] +
              [highlight(r[k]["text"], tk) for k in ("golden", "relevant", "irrelevant", "counterfactual")] + [""] * 6)
widths = [5, 15, 30, 25, 55, 55, 40, 55, 11, 11, 11, 11, 15, 35]
for c, w in zip("ABCDEFGHIJKLMN", widths):
    ws.column_dimensions[c].width = w
for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
for cell in ws[1]:
    cell.font = Font(bold=True); cell.fill = PatternFill("solid", fgColor="DDEBF7")
for col in "IJKLM":
    for i in range(2, 22):
        ws[f"{col}{i}"].fill = PatternFill("solid", fgColor="FFF2CC")
dv = DataValidation(type="list", formula1='"TRUE,FALSE"', allow_blank=True); ws.add_data_validation(dv); dv.add("I2:M101")
ws.freeze_panes = "C2"
g = wb.create_sheet("huong_dan")
g.append(["Cờ", "Đạt (TRUE) khi"])
for k, v in RULES:
    g.append([k, v])
g.append([])
for t in ["Đọc đủ 4 đoạn của mỗi câu rồi điền TRUE/FALSE cho cả 5 cờ, kể cả khi câu đã hỏng ở cờ trước.",
          "Không mở data_validation.csv, second_annotator/ hay kết quả mô hình trước khi điền xong (gắn nhãn mù).",
          "Ghi lý do ngắn ở cột ghi_chu cho mọi ô FALSE và các ca phân vân.",
          "Chữ đỏ đậm = từ trong cột answers xuất hiện trong đoạn văn (so khớp tự động như Ctrl+F, KHÔNG phải nhãn). Bạn vẫn tự quyết: chữ đỏ có thể chỉ là trùng từ; đáp án cũng có thể xuất hiện dưới dạng khác mà không được tô.",
          "Nếu có người thứ hai: người đó chỉ điền 20 dòng đầu (tô vàng) vào một bản copy riêng, không xem bản của bạn."]:
    g.append(["", t])
g.column_dimensions["A"].width = 18; g.column_dimensions["B"].width = 120
for row in g.iter_rows():
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
g["A1"].font = g["B1"].font = Font(bold=True)
wb.save(out / "human_review_100.xlsx")
print("ok", len(pick), pick[:3])
