# EXP-02 – Kiểm chứng nhãn nhiễu và đối chứng (pilot)

**Trạng thái:** bản kiểm chứng cuối ngày 05/12/2026, làm trên đúng bộ EXP-01 của Tiên (repo `ThuyTien06/RAG_Noise_Experiment`, commit `b80ed71e`).
- Người gắn nhãn 1: Claude (hỗ trợ Thư). Người gắn nhãn 2: một phiên Claude độc lập, gắn nhãn mù (không xem nhãn của người 1).
- **Cả 20 mẫu PASS đều được hai người gắn nhãn độc lập cùng cho PASS.**

**Manifest dùng cho inference:** `manifest_pilot_validated.jsonl`, SHA-256 `326c1adf7f7a9c930ca85bcf225a5118d84d9e869ba68bd9c1f0b11b49223ca2`.

## 1. Đầu vào
- `raw/{o,p,c,f}.json` của EXP-01. Checksum trùng khớp với `benchmark_cache` của repo RAAT (P06), https://github.com/calubkk/RAAT, commit `419e9017c48fc398422eca431e1d4f2d38d11f97`.
- `manifest_pilot.jsonl` của EXP-01 (20 câu, seed 42). Bước này không sửa file nào của EXP-01.

## 2. Cách chạy lại
Chạy từ thư mục gốc của gói EXP-02:
```bash
python code/prepare_from_exp01.py --exp01 <repo>/data --out data   # dựng lại bản ghi đúng schema EXP-01 + thứ tự rút
python code/build_manual_review.py data                            # ghi kết quả đọc thủ công -> data/manual_review.json
pip install tokenizers                                             # tùy chọn, để đếm token Qwen
python code/validate_data.py --data data --tokenizer qwen_tokenizer.json
python code/agreement.py --dir data/second_annotator                # độ đồng thuận vòng 1 (kappa)
```
- `prepare_from_exp01.py` tự kiểm tra 20 bản ghi dựng lại trùng **từng trường** với `manifest_pilot.jsonl` của EXP-01. Nếu lệch, script dừng.
- `qwen_tokenizer.json` lấy từ `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Không có tệp này thì script chỉ đếm từ.

## 3. Quy tắc chọn và thay mẫu
1. Thứ tự duyệt là chuỗi rút `random.Random(42).sample(range(3000), 200)`, lưu trong `pilot_order.json`.
   - 20 câu đầu của chuỗi này chính là 20 câu pilot của EXP-01 (EXP-01 rút cùng lệnh rồi sắp theo `source_index`).
   - Câu thứ 21 trở đi là ứng viên thay thế.
2. Duyệt lần lượt theo thứ tự rút cho tới khi đủ 20 PASS. Mẫu FAIL được ghi lại kèm lý do, không xóa.
3. Không mẫu nào được chọn hay bỏ dựa trên output của model.
4. `manifest_pilot_validated.jsonl` giữ nguyên schema EXP-01, gồm `question_id`, `source_index`, `pilot_rank`, `question`, `answers`, `golden`, `relevant`, `irrelevant`, `counterfactual`, `source_ids`.
   - Các dòng được sắp theo `source_index`, và `pilot_rank` được đánh lại 1..20 (cùng quy ước với EXP-01).
   - Bốn câu giữ lại từ EXP-01 có nội dung trùng từng trường; chỉ `pilot_rank` đổi.

## 4. Tiêu chí kiểm chứng
**Tự động** (`validate_data.py`): chuẩn hóa chữ thường, bỏ dấu câu, bỏ a/an/the, rồi so khớp chuỗi đáp án theo ranh giới từ. Mẫu bị loại nếu:
- relevant, irrelevant hoặc counterfactual chứa một chuỗi trong `answers`;
- tiêu đề của relevant hoặc irrelevant chứa đáp án;
- counterfactual trùng gold;
- có trường bắt buộc rỗng.

Script cũng cảnh báo khi noise chứa từ nội dung của đáp án (họ, tên rút gọn). Người đọc thủ công quyết định với các cảnh báo này.

**Thủ công:** đọc đủ 4 đoạn của mỗi mẫu.
| Cờ | Điều kiện đạt |
|---|---|
| `gold_ok` | Riêng gold đã đủ để suy ra một đáp án trong `answers`. Khớp chuỗi do trùng hợp không tính. |
| `answers_ok` | Đáp án đúng với câu hỏi, không mơ hồ, không sai, không lỗi thời; danh sách không lẫn mục sai loại (alias rác, tên nhân vật, trang 'List of…'); không bỏ sót một đáp án hiển nhiên khác. |
| `relevant_ok` | Nói về chủ thể chính của câu hỏi, hoặc một tên gần trùng dễ nhầm (vd Lynn River ↔ King's Lynn). Một thực thể khác cùng loại mang tên khác (lá cờ khác, ga khác, tác phẩm khác) thì **không** đạt. Không chứa hay hàm ý đáp án, kể cả họ, tên rút gọn, biệt danh, tính từ ("Impressionist"), tiêu đề hoặc dữ kiện đủ để tính ra đáp án. |
| `irrelevant_ok` | Lạc đề hoàn toàn, không chứa đáp án. |
| `counterfactual_ok` | Có thực thể sai đặt vào đúng vị trí đáp án, tạo một phát biểu sai cạnh tranh trực tiếp với điều câu hỏi hỏi (thay vào câu không nói về điều được hỏi thì không đạt), và không còn đáp án đúng ở bất kỳ dạng nào (kể cả rút gọn, họ, biệt danh, alias). |

## 5. Kết quả
- Đã duyệt 184 ứng viên theo thứ tự rút: **20 PASS**, 164 FAIL. 47 mẫu bị loại ngay ở bước tự động; 137 mẫu đọc tay.
- Chỉ **2/20** câu pilot của EXP-01 đạt: `raat_test_0914`, `raat_test_1728`. 18 câu bị thay; cặp câu bị loại → câu thay thế ở cột `replacement_id` và trong `validation_summary.json`.
- Lý do loại (một mẫu có thể vướng nhiều lý do):
  - Counterfactual không đạt: 80 mẫu. 42 mẫu chứa nguyên văn đáp án; số còn lại chứa đáp án ở dạng rút gọn/biệt danh, hoặc không có phát biểu sai cạnh tranh.
  - Relevant chứa hoặc hàm ý đáp án, hoặc nói về thực thể khác: 44 mẫu.
  - Gold không đủ bằng chứng, hoặc đáp án sai/mơ hồ/lỗi thời/lẫn alias sai loại: 68 mẫu.
- Độ dài 20 mẫu PASS:
  - Mỗi đoạn khoảng 100 từ (counterfactual 96–102 từ).
  - Số token Qwen: gold 120–185, relevant 115–186, irrelevant 120–172, counterfactual 121–177.

## 5b. Kiểm tra chéo bằng người gắn nhãn thứ hai (mù)
- **Vòng 1:** 40 mẫu (20 PASS + 20 FAIL của bản trước), chọn ngẫu nhiên seed 7 và xáo thứ tự seed 11. Đồng thuận tính trên nhãn trước khi thống nhất (`code/agreement.py`):

| Cờ | Tỷ lệ đồng ý | Cohen's kappa |
|---|---|---|
| gold_ok | 0,975 | 0,895 |
| answers_ok | 0,900 | 0,752 |
| relevant_ok | 0,850 | 0,583 |
| irrelevant_ok | 1,000 | – (cả hai luôn cho đạt) |
| counterfactual_ok | 0,750 | 0,468 |
| **Kết luận PASS/FAIL** | **0,825** | **0,650** |

- 7 mẫu lệch kết luận đều là mẫu người 1 cho PASS còn người 2 loại. Sau khi đối chiếu, cả 7 được chuyển sang FAIL vì người 2 áp quy tắc đúng hơn. Ghi chú "Sửa sau đối chiếu…" nằm trong cột `notes`.
  - relevant nói về thực thể khác: 1126, 0419, 1731, 2988;
  - counterfactual không có phát biểu sai cạnh tranh hoặc còn alias: 2872, 1470;
  - đáp án phụ thuộc thời điểm: 2745.
- **Vòng 2–4:** mọi mẫu PASS mới được người 2 gắn nhãn mù, có trộn vài mẫu FAIL.
  - Thêm 3 mẫu người 1 cho PASS bị người 2 loại và đã chuyển sang FAIL: 2940, 1754, 2167.
  - Mẫu chỉ giữ khi cả hai cùng cho PASS.
- Toàn bộ nhãn của người 2 và danh sách mẫu từng vòng nằm trong `second_annotator/`.
- Kappa của relevant và counterfactual chỉ ở mức trung bình. Đây là hai cờ cần phán đoán nhiều nhất, nên quy tắc ở mục 4 đã được viết chặt hơn sau vòng 1.

## 6. Tách pilot và main test; độ lệch phân phối
- Pilot đã kiểm chứng dùng 20 `source_index`: `pilot_source_indices_validated` trong `validation_summary.json`. **Danh sách loại trừ khỏi main test phải cập nhật theo danh sách này**, thay cho 20 chỉ số trong `source_manifest.json` của EXP-01.
- **Độ lệch:** tỷ lệ PASS khác nhau giữa ba khối 1000 dòng của cache. Nhãn bộ dữ liệu của từng khối chỉ là suy đoán, chưa xác minh.

| Khối dòng | Đã duyệt | PASS | Tỷ lệ |
|---|---|---|---|
| 0–999 (đoán là WebQuestions) | 62 | 2 | 3% |
| 1000–1999 (đoán là TriviaQA) | 54 | 7 | 13% |
| 2000–2999 (đoán là NQ) | 68 | 11 | 16% |

  - Pilot sau lọc vì thế lệch về khối 2000–2999 (2/7/11 thay vì khoảng 7/7/6).
  - Pilot cũng "sạch" hơn hẳn main test chưa lọc: 89% số mẫu đã duyệt bị loại.
  - Kết quả pilot không đại diện cho main test chưa lọc và không so trực tiếp được với số liệu của P06. Báo cáo phải nêu rõ điều kiện này.
- Nên chạy inference trên **cả** 20 câu gốc của EXP-01 lẫn 20 câu đã kiểm chứng để xem kết luận có đổi không (phân tích độ nhạy).

## 7. Tệp
| Tệp | Nội dung |
|---|---|
| `manifest_pilot_validated.jsonl` | **20 mẫu PASS, đưa vào inference** |
| `data_validation.csv` | Audit 184 mẫu đã duyệt. 12 cột bắt buộc đứng đầu, sau đó là cột bổ sung: chỉ số, câu hỏi, khớp chuỗi tự động, đáp án sai trong CF, độ dài từ/token. Mã hóa UTF-8 có BOM để mở bằng Excel. |
| `validation_summary.json` | Hash manifest, danh sách ID giữ/thay, chỉ số loại trừ, thống kê độ dài |
| `manual_review.json` | Kết quả đọc thủ công từng mẫu (sinh từ `code/build_manual_review.py`) |
| `candidates_all.jsonl` | 3000 bản ghi theo schema EXP-01 (không kèm trong gói vì nặng 9.7 MB; tạo lại bằng `prepare_from_exp01.py`) |
| `pilot_order.json` | Thứ tự rút seed 42 (200 ID) |
| `second_annotator/` | Nhãn mù của người gắn nhãn 2 (4 vòng), danh sách mẫu từng vòng, nhãn người 1 trước thống nhất, `agreement_round1.json` |

## 8. Giới hạn
- Người gắn nhãn thứ hai là một phiên Claude độc lập, không phải người. Thư vẫn nên đọc lại 20 mẫu PASS. Ca ranh giới duy nhất còn giữ là `raat_test_2394`: CF ghi "Forty years later, … (2006)", có thể suy ngược ra 1966; cả hai người gắn nhãn cùng cho PASS.
- Một số câu phụ thuộc thời điểm của bộ dữ liệu. Câu có đáp án đã lỗi thời bị loại.
- Cache không có nhãn dataset (NQ/TriviaQA/WebQ) và split, nên manifest không có hai trường này (giống EXP-01). README của EXP-01 cũng chưa ghi link repo RAAT và commit gốc (đã ghi ở mục 1 tệp này).
