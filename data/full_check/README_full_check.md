# EXP-05 (Thư) – Kiểm tra dữ liệu và chất lượng nhãn cho Full Experiment

**Phạm vi:** toàn bộ 3.000 câu RAG-Bench (raw/o, p, c, f.json). Kiểm tra tự động trên cả 3.000 câu; chất lượng nhãn thủ công chỉ trên mẫu, không đọc toàn bộ. Không sửa dữ liệu hay kết quả pilot; mọi đầu ra nằm trong thư mục này.
**Người kiểm:** Claude (soát hỗ trợ Thư) – chờ Thư duyệt. Ngày 06/12/2026; đối chiếu manifest full của Tiên sau commit `2c2357a`.

## Cách chạy lại
Chạy từ thư mục gốc repo:
```bash
python code/check_full_data.py --raw data/raw --out data/full_check --tokenizer qwen_tokenizer.json
python code/gold_missing_review.py --out data/full_check
python code/agreement_exp05.py --manual data/data_validation.csv --dir data/full_check/second_annotator_exp05
# Có kèm đối chiếu manifest full của Tiên (đã chạy cho bản trong thư mục này):
python code/check_full_data.py --raw data/raw --out data/full_check --tokenizer qwen_tokenizer.json --manifest data/candidates_all.jsonl
```
`qwen_tokenizer.json` là tokenizer của Qwen/Qwen2.5-3B-Instruct, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (file `tokenizer.json` của model trên Hugging Face, không có sẵn trong repo). Nếu không truyền `--tokenizer`, script chỉ đếm từ; các kết quả khác không đổi.

## 1. Tính nhất quán (3.000 câu, tự động) – đạt
| Kiểm tra | Kết quả |
|---|---|
| Checksum 4 file raw so với RAAT `benchmark_cache` (commit `419e9017`) | Khớp cả 4 file |
| Số dòng mỗi file | 3.000 |
| Câu hỏi và answers khớp giữa o/p/c/f theo từng dòng | 0 lệch |
| Đoạn đầu (ctx[0]) của p/c/f trùng gold trong o | 0 lệch |
| Số đoạn mỗi file (o: 1; p, c, f: 2) | 0 lệch |
| Trường rỗng (question, answers, text của 4 đoạn) | 0 (đoạn counterfactual chỉ có `text`, không có `title`/`id` – đúng như dữ liệu gốc, nên `source_ids.counterfactual` = null) |
| Câu hỏi trùng nhau (sau chuẩn hóa) | 0 |
| Đoạn relevant hoặc counterfactual trùng hệt gold | 0 |
| Đoạn irrelevant trùng hệt đoạn relevant | **2** (`raat_test_2674`, `raat_test_2741`) – lỗi nhãn |
| 20 câu pilot đã kiểm chứng (EXP-02) khớp dữ liệu raw | Khớp |
| Khối 1.000 dòng ↔ bộ dữ liệu gốc (raw không có cột dataset, xác minh qua đặc trưng câu hỏi, `block_profile`) | 0–999: 0% viết hoa đầu câu, 100% kết thúc "?", trung vị 1 đáp án → **WebQuestions**. 1000–1999: 92,8% viết hoa, nhiều alias (trung vị 9 đáp án) → **TriviaQA**. 2000–2999: 0% viết hoa, 0% có "?" → **NQ**. Ranh giới tại 1000 và 2000 rõ ràng. |
| Độ dài đoạn | Mỗi đoạn khoảng 100 từ; 105–321 token Qwen (trung vị 140–141). Prompt 2 đoạn dài nhất (tính cả system prompt và chat template của Qwen) là 552 token, không có nguy cơ bị cắt. |

**Manifest toàn bộ dataset của Tiên (`data/candidates_all.jsonl`, PR #4, commit `7667801`): đạt.**
- 3.000 dòng; `question_id` và `source_index` không trùng, phủ đủ 0–2999; schema giống manifest pilot.
- Từng bản ghi trùng với bản ghi dựng lại từ raw theo quy tắc `data/prepare_data.py`: **0 lệch**.
- File trùng từng byte với file sinh bởi `code/prepare_from_exp01.py` (EXP-02).

Hai lưu ý cho người chạy và người đánh giá:
1. **SHA-256 phụ thuộc kiểu xuống dòng.** Bản trên GitHub (LF) có SHA-256 `abfe83cf666cc03beb3fccf3c1b84948fb4d9f6dbfcbd349f23e0f99609cd017`. Giá trị `66a95d10…` trong `full_manifest_report.json` là của bản CRLF trên máy Windows; nội dung giống hệt. `run_experiment.py` ghi hash theo file trên đĩa, nên `run_config.json` sẽ ra `abfe83…` nếu chạy trên Colab/Linux và `66a95d…` nếu chạy trên Windows. Cả hai đều hợp lệ; khi đối chiếu, dùng `evaluate.py` với chuẩn hóa xuống dòng.
2. **`pilot_rank` đánh dấu pilot gốc của EXP-01, không phải pilot đã chạy.** 20 dòng có `pilot_rank` là 20 câu pilot ban đầu, trong khi `pilot_01` chạy trên 20 câu đã kiểm chứng (`manifest_pilot_validated.jsonl`). Hai bộ chỉ trùng 2 câu (`raat_test_0914`, `raat_test_1728`). Nếu cần loại câu pilot khỏi Full Experiment, dùng `pilot_source_indices_validated` trong `data/validation_summary.json` (hoặc cột `in_pilot_validated` trong `full_auto_checks.csv`), **không dùng `pilot_rank`**.

## 2. Chất lượng nhãn tự động (3.000 câu)
Một đoạn bị đánh dấu "chứa đáp án" nếu một chuỗi trong `answers` xuất hiện nguyên văn theo ranh giới từ, theo cách chuẩn hóa của EXP-02 hoặc của `evaluate.py` (EM). Chuẩn hóa EXP-02 (`validate_data.norm`) coi cả nháy cong và gạch ngang dài (‘ ’ “ ” – —) là dấu câu; nếu chỉ dùng dấu câu ASCII, các con số dưới đây lệch vài câu (ví dụ counterfactual 693 thay vì 699, gold không chứa đáp án 84 thay vì 80, auto_clean 2.215 thay vì 2.213) và không đổi kết luận nào. `run_experiment.py` chỉ đưa trường `text` vào model, nên tiêu đề được báo riêng.

| Vấn đề | Số câu | Tỷ lệ | Ảnh hưởng tới Full Experiment |
|---|---|---|---|
| Counterfactual vẫn chứa đáp án đúng | **699** | 23.3% | Các điều kiện N-C, F-C, R-C bị đánh giá nhẹ tay: model có thể chép đáp án đúng ngay từ đoạn "sai" |
| Gold không chứa đúng chuỗi đáp án | 80 | 2.7% | B1 và các điều kiện có gold bị chặn trần (xem mục 3b) |
| Text đoạn relevant chứa đáp án | 22 | 0.7% | N-R/F-R/R-R bị đánh giá nhẹ tay |
| Text đoạn irrelevant chứa đáp án | 19 | 0.6% | Như trên với N-I/F-I/R-I |
| Đoạn irrelevant trùng đoạn relevant | 2 | 0.07% | Nhãn sai |
| Tiêu đề relevant / irrelevant chứa đáp án | 114 / 1 (112 / 1 chỉ ở tiêu đề) | 3.8% / 0.03% | Không ảnh hưởng vì model không thấy tiêu đề |
| **Không vướng lỗi tự động nào ("auto_clean")** | **2.213** | 73.8% | Dùng cho phân tích độ nhạy |

Tỷ lệ counterfactual còn đáp án khác nhau theo khối 1.000 dòng (WebQ / TriviaQA / NQ, xem mục 1): 26.7% (0–999), 33.6% (1000–1999), 9.6% (2000–2999). Chi tiết theo từng câu nằm ở `full_auto_checks.csv`; theo khối ở `full_check_report.json`.

## 3. Chất lượng nhãn thủ công trên mẫu
**a) Mẫu ngẫu nhiên 184 câu (tái sử dụng EXP-02).** Đây là 184 câu đầu của chuỗi rút `random.Random(42).sample(range(3000), 200)`, đã được đọc ở EXP-02 theo 5 tiêu chí (gold_ok, answers_ok, relevant_ok, irrelevant_ok, counterfactual_ok), có kiểm tra chéo mù bởi người gắn nhãn thứ hai. Ở EXP-02 mới có 57/137 câu đọc tay được người 2 đọc lại (kappa 0,65 cho kết luận PASS/FAIL ở vòng 1). EXP-05 cho người 2 đọc mù nốt 80 câu còn lại, nên **cả 137 câu đều đã có hai người gắn nhãn** (`second_annotator_exp05/`).
- Tỷ lệ câu đạt đủ 5 tiêu chí: **20/184 = 10.9%** (Wilson 95%: 7.2–16.2%).
- Theo khối: 3.2% (0–999), 13.0% (1000–1999), 16.2% (2000–2999).
- **Kết luận PASS/FAIL vững:** ở 80 câu mới đọc lại, hai người đồng ý 80/80 (đều FAIL). Trên cả 137 câu, hai người cùng ra đúng 20 PASS.
- **Tỷ lệ lỗi từng tiêu chí trên 137 câu đọc tay là một khoảng**, từ "cả hai người cùng cho lỗi" đến "ít nhất một người cho lỗi":

| Tiêu chí | Tỷ lệ lỗi | Kappa trên 80 câu mới |
|---|---|---|
| gold | 25.5–31.4% | 0,85 |
| answers | 31.4–44.5% | 0,61 |
| relevant | 24.1–36.5% | 0,60 |
| counterfactual | 27.0–59.1% | 0,26 |
| irrelevant | 0% | – (cả hai luôn cho đạt) |

  Bản v3 ghi các tỷ lệ theo người 1 (gold 26.3%, answers 33.6%, relevant 24.8%, counterfactual 27.7%), nên **thấp hơn thực tế**. Nguyên nhân: ở EXP-02, khi một câu đã FAIL vì gold hoặc answers, người 1 không chấm kỹ các cờ còn lại vì kết luận không đổi; người 2 chấm đủ cả 5 cờ. Counterfactual lệch nhiều nhất (người 1 cho lỗi 38 câu, người 2 cho lỗi 80 câu); lý do người 2 nêu chủ yếu là phép thay thế nằm ở câu không nói về điều được hỏi, hoặc vẫn còn dạng khác của đáp án. Vì vậy chỉ nên dùng **tỷ lệ PASS (10.9%)** làm con số chính; tỷ lệ từng cờ chỉ để tham khảo. Số liệu: `flag_rates_137.json`, `agreement_exp05.json`.
- Bộ lọc tự động chưa đủ: trong 135 câu "auto_clean" của mẫu, chỉ 20 câu đạt đủ 5 tiêu chí khi đọc tay; riêng gold sai ở 32–39/131 câu auto_clean được đọc tay (24–30%). Cả 20 câu đạt đều nằm trong auto_clean, nhưng chưa đo được tỷ lệ bộ lọc loại nhầm vì 43/49 câu bị loại chưa được đọc tay.
- Lưu ý: tiêu chí của EXP-02 rất chặt, vì được thiết kế để chọn pilot sạch. Ví dụ answers có alias rác hoặc counterfactual không tạo được đáp án sai cạnh tranh đều bị tính là lỗi. Tỷ lệ 10.9% là cận dưới của "dữ liệu dùng được", không phải tỷ lệ câu bị chấm sai.

**b) Gold không chứa đáp án: đọc 20/80 câu (`random.Random(42).sample`).** 13 câu là lỗi nhãn thật: gold nói chuyện khác, hoặc answers sai/vô nghĩa. 7 câu chỉ khác cách viết (Honshū/Honshu, Colombian/Colombia, số nhiều). Tỷ lệ lỗi 65% (Wilson 95%: 43–82%), tức khoảng 35–66 trong 80 câu này có gold hỏng. Con số này **chỉ tính trong 80 câu gold không chứa chuỗi đáp án**; phần lớn lỗi gold nằm ở các câu gold có chứa chuỗi đáp án nhưng không thật sự trả lời câu hỏi (24–30% trong mẫu mục 3a). Người kiểm độc lập đọc mù lại mẫu này: đồng ý 20/20 nhãn. Xem `gold_missing_review.csv`.

## 4. Đề xuất cho Full Experiment
1. **Chồng lấn với pilot.** 3.000 câu gồm 20 câu pilot đã kiểm chứng (đã chạy ở pilot_01) và 20 câu pilot gốc của EXP-01 (chưa chạy với model); hai bộ trùng 2 câu, tổng 38 câu khác nhau. README của EXP-01 ghi phải loại pilot khỏi main test. Đề xuất: chạy đủ 3.000 câu, báo cáo thêm số liệu trên **2.980 câu ngoài pilot đã kiểm chứng** (bộ đã chạy ở pilot_01); nếu nhóm muốn loại cả pilot gốc thì còn 2.962 câu. Cột `in_pilot_validated` và `in_pilot_original` trong `full_auto_checks.csv` đã đánh dấu sẵn.
2. **Phân tích độ nhạy (cho Quang).** Ngoài kết quả trên 3.000 câu (so được với P06), nên tính lại:
   - các điều kiện counterfactual (N-C, F-C, R-C) trên 2.301 câu có counterfactual không chứa đáp án (`counterfactual_has_answer = False`; 2.307 nếu chỉ dùng dấu câu ASCII);
   - toàn bộ điều kiện trên 2.213 câu `auto_clean` (`auto_clean_ids.txt`).
   Nếu kết luận đổi giữa các tập này thì đó là hệ quả của nhãn nhiễu, cần nêu trong báo cáo.
3. **So với pilot.** Pilot (20 câu) được chọn chặt theo 5 tiêu chí, nên "sạch" hơn hẳn 3.000 câu. Chênh lệch giữa pilot và full một phần đến từ chất lượng nhãn chứ không chỉ do cỡ mẫu.
4. Không cần sửa dữ liệu raw. Mọi bộ lọc trên đều xác định được từ cột trong `full_auto_checks.csv`, không chọn theo kết quả model.

## 5. Kiểm chứng lại kết quả
Một người kiểm độc lập (phiên Claude riêng) đã tự viết lại toàn bộ kiểm tra, không dùng script ở đây:
- Kiểm tra nhất quán, đối chiếu manifest, SHA-256, chồng lấn pilot, mẫu 184 câu (PASS, CI, cờ lỗi, bảng chéo với auto_clean) và độ dài prompt: **khớp hoàn toàn**.
- Đếm nhãn tự động: khớp từng câu (kể cả `auto_clean_ids.txt`) khi dùng cùng quy tắc dấu câu ở mục 2.
- Đọc mù 20 câu gold không chứa đáp án: đồng ý 20/20 nhãn.
- Cột `flag_fail_among_manually_read` trong `full_check_report.json` vẫn là số của người 1; số đã gộp hai người nằm ở `flag_rates_137.json`.
- Không kiểm chứng được tại chỗ: checksum so với RAAT (đã đối chiếu trực tiếp với `benchmark_cache` ở EXP-02).

## 6. Tệp
| Tệp | Nội dung |
|---|---|
| `full_check_report.json` | Toàn bộ số liệu phần 1–3, theo khối, độ dài, đối chiếu manifest full của Tiên |
| `full_auto_checks.csv` | 3.000 dòng: cờ lỗi tự động, cờ pilot, độ dài từ/token từng đoạn, `auto_clean` |
| `auto_clean_ids.txt` | 2.213 `question_id` không vướng lỗi tự động nào |
| `gold_missing_review.csv`, `gold_missing_review_summary.json` | Đọc tay 20 câu gold không chứa đáp án |
| `second_annotator_exp05/` | Đọc mù lần hai 80 câu: danh sách câu (`selection_A/B.json`), nhãn người 2 (`annotator2_A/B.json`), quy tắc đưa cho người 2 (`RULES.md`, giữ nguyên mục 4 của EXP-02), đồng thuận (`agreement_exp05.json`), tỷ lệ lỗi từng cờ trên 137 câu (`flag_rates_137.json`) |
| `../../code/check_full_data.py`, `../../code/gold_missing_review.py`, `../../code/agreement_exp05.py` | Script chạy lại |
