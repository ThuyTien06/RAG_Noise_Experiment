# EXP-05 – Kiểm tra nhãn bởi người thật (100 câu)

**Mục đích.** Hai người gắn nhãn ở EXP-02/EXP-05 đều là phiên Claude và lệch nhau nhiều ở cờ counterfactual (κ = 0,26 trên 80 câu). Thư cần đọc lại một mẫu để có kiểm chứng bởi người thật.

**Mẫu.** Gồm 100 câu rút ngẫu nhiên (seed 2026) từ 137 câu đã đọc tay ở mẫu 184 câu. Cả 137 câu đều đã có hai nhãn Claude, nên nhãn người so được trực tiếp với cả hai. Trong 100 câu có 12 câu PASS và 58 câu thuộc lượt đọc lại của EXP-05.
- Danh sách câu: `selection_human.json`.
- Tạo lại file bằng `python code/make_human_review.py --out data/full_check/human_review`.

**Dòng hiệu chuẩn.** Dòng 1–5 được dùng để luyện quy tắc: Thư đã gắn nhãn thử, rồi đối chiếu với quy tắc cùng Claude, nên các dòng này không còn mù. `compare_human.py` mặc định bỏ qua chúng (`--calibration 5`). Mẫu chính thức là các dòng từ 6 trở đi (dòng 6–55 nếu làm 50 câu).

**Cách làm.**
- Mở `human_review_100.xlsx`, sheet `huong_dan` có quy tắc, giữ nguyên quy tắc của EXP-02. Từ trong đáp án xuất hiện ở đoạn văn được tô đỏ (so khớp chuỗi tự động, không phải nhãn).
- Điền TRUE/FALSE cho 5 cờ ở sheet `gan_nhan`. Đọc mù, không xem nhãn Claude trước khi điền xong.
- Nếu có người thứ hai, người đó điền 20 dòng tô vàng vào một bản copy tên `human_review_100_nguoi2.xlsx`.

**Tính kết quả.**
- Chạy `python code/compare_human.py --dir data/full_check/human_review`. Nếu có người thứ hai, thêm `--second data/full_check/human_review/human_review_100_nguoi2.xlsx`.
- Kết quả ghi vào `human_agreement.json`:
  - tỷ lệ lỗi theo người cho từng cờ, kèm Wilson 95%;
  - κ giữa người và từng phiên Claude;
  - ở các câu hai phiên Claude lệch nhau, người đứng về phía phiên nào.

**Người đọc / ngày:** Nguyễn Minh Thư, 07/12/2026. Thư điền dòng 1–50. Dòng 1–5 là dòng hiệu chuẩn, nên mẫu chính thức gồm 45 câu (dòng 6–50). Sau lượt đầu, Thư bổ sung lý do cho 5 dòng (16, 24, 28, 45, 47) vì ghi chú chưa khớp với nhãn. Nhãn TRUE/FALSE giữ nguyên, không sửa theo Claude.

**Kết quả** (`human_agreement.json`, 45 câu):

| Tiêu chí | Người đánh lỗi | κ người–Claude 1 / 2 | κ Claude 1–2 trên cùng 45 câu |
|---|---|---|---|
| Đạt đủ 5 tiêu chí | 35 không đạt (đạt 10/45 = 22,2%, Wilson 12,5–36,3%; Claude: đạt 3/45) | 0,06 / 0,06 | 1,00 |
| gold | 12 (26,7%) | 0,45 / 0,47 | 0,91 |
| answers | 5 (11,1%) | 0,26 / 0,25 | 0,77 |
| relevant | 24 (53,3%) | 0,40 / 0,60 | 0,67 |
| irrelevant | 0 | – (đồng thuận 100%) | – |
| counterfactual | 7 (15,6%) | 0,04 / 0,09 | 0,33 |

Nhãn counterfactual gần như không đồng thuận giữa người và mô hình. Một người đọc với 45 câu chưa đủ để coi nhãn Full là đã xác minh.
