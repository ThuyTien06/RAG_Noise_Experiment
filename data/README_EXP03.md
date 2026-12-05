# EXP-03 – Chạy generator và filter (Nam)

Chạy 11 conditions trên manifest đã validated (EXP-02): B0, B1, N-I/R/C, F-I/R/C, R-I/R/C.

## Cài đặt (Colab GPU)
    pip install -r code/requirements.txt

## Kiểm tra pipeline (không cần GPU/model)
    python code/run_experiment.py --manifest data/manifest_pilot_validated.jsonl --dry-run
Chỉ để test; kết quả `_dry` KHÔNG dùng làm số liệu.

## Chạy pilot thật
    python code/run_experiment.py --manifest data/manifest_pilot_validated.jsonl --phase pilot \
        --run-id pilot_01 --model Qwen/Qwen2.5-3B-Instruct --model-revision <commit-hash>
Thiếu VRAM: dùng `--model Qwen/Qwen2.5-1.5B-Instruct` và khóa trước main.

## Resume
Chạy lại đúng lệnh với cùng `--run-id`: cặp (question_id, condition_id) đã `ok` được bỏ qua, cặp lỗi được chạy lại.
Dòng được ghi ngay vào `raw_predictions.jsonl` sau mỗi lượt sinh.

## Đầu ra: runs/<phase>/<run_id>/
- run_config.json – model/encoder, revision, prompt, seed, decoding, dtype, GPU, phiên bản thư viện, hash manifest
- raw_predictions.jsonl / .csv – 1 dòng cho mỗi question_id × condition_id (20×11 = 220)
- run_log.txt, failure_log.csv (nếu có lỗi)
Exit code 0 = đủ 220 dòng ok; 1 = partial.

## Quy tắc đã cài đặt
- Manifest: JSONL (schema EXP-01 trong data/) cần question_id, question, answers, golden, irrelevant, relevant, counterfactual; mỗi passage là dict, chỉ dùng trường `text` (không dùng title/score/has_answer).
- Prompt: một template tiếng Anh cho mọi condition; greedy, do_sample=False, max_new_tokens=32. B0: context rỗng.
- N-*: 2 đoạn (gold + noise); thứ tự gold/noise ngẫu nhiên theo sha256(seed|ID|order), dùng chung 3 loại noise.
- F-*: all-MiniLM-L6-v2, cosine(q, passage), giữ top-1, tie-break vị trí nhỏ hơn; không đọc answers/nhãn gold. Lưu similarity_scores, selected_passage_index, filter_latency_s.
- R-*: giữ 1 đoạn theo index 0/1 từ sha256(seed|ID|keep), dùng chung 3 loại noise; không dựa vào đáp án/output.
- gold_retained: B0 = trống; còn lại true/false theo đoạn được đưa vào generator.
- Latency: warmup 3 lượt, đồng bộ CUDA; tách generation và filter. Lỗi (kể cả OOM) được retry 2 lần và ghi `status=error`, không bỏ im lặng.
