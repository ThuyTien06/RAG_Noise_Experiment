"""Unit test cho phần mới của EXP-04: chọn ca phân tích lỗi, bảo vệ file điền tay, tập con độ nhạy.
Chạy: python code/test_pipeline.py"""
import sys, tempfile, unittest, random
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402
import sensitivity as sens  # noqa: E402


def fake_data(n_per_block=40, seed=1):
    """3 khối x n câu; B1 đúng, N-C sai, F-C mất gold -> mọi câu đều là ứng viên của cả hai loại ca."""
    rng = random.Random(seed)
    man, scored, raw = [], [], []
    for i in range(3 * n_per_block):
        q = f"q{i:04d}"
        man.append({"question_id": q, "source_index": i // n_per_block * 1000 + i % n_per_block,
                    "question": "?", "answers": ["a"], "golden": {"text": "x a y"}})
        for c in ["B0", "B1", "N-I", "N-R", "N-C", "F-I", "F-R", "F-C", "R-I", "R-R", "R-C"]:
            em = 1.0 if c in ("B1", "F-I") else 0.0
            scored.append({"question_id": q, "condition_id": c, "status": "ok", "em": em, "f1": em,
                           "raw_output": "a" if em else "b",
                           "gold_retained": (False if c.startswith("F-") and c != "F-I" else True) if c != "B0" else None})
            raw.append({"question_id": q, "condition_id": c, "context_roles": '["gold"]' if c in ("B1", "N-C") else '["counterfactual"]',
                        "context_passages": '["x a y"]' if c in ("B1", "N-C") else '["noise"]'})
    return pd.DataFrame(man), pd.DataFrame(scored), pd.DataFrame(raw)


class TestErrorSampling(unittest.TestCase):
    def setUp(self):
        self.man, self.scored, self.raw = fake_data()

    def test_stratified_balanced_unique_deterministic(self):
        a = ev.build_error_analysis(self.scored, self.raw, self.man, sampling="stratified", seed=42)
        b = ev.build_error_analysis(self.scored, self.raw, self.man, sampling="stratified", seed=42)
        self.assertEqual(len(a), 10)
        self.assertEqual(list(a.question_id), list(b.question_id))            # cùng seed -> cùng mẫu
        self.assertEqual(a.question_id.nunique(), 10)                          # mỗi câu một lần
        self.assertEqual(set(a.block), {0, 1, 2})                              # phủ cả 3 khối
        self.assertEqual(sorted(a.selection_reason.value_counts().tolist()), [5, 5])

    def test_different_seed_changes_sample(self):
        a = ev.build_error_analysis(self.scored, self.raw, self.man, sampling="stratified", seed=1)
        b = ev.build_error_analysis(self.scored, self.raw, self.man, sampling="stratified", seed=2)
        self.assertNotEqual(list(a.question_id), list(b.question_id))

    def test_first_mode_takes_lowest_ids(self):
        a = ev.build_error_analysis(self.scored, self.raw, self.man, sampling="first")
        self.assertTrue(all(q <= "q0010" for q in a.question_id))

    def test_gold_excerpt_never_empty(self):
        a = ev.build_error_analysis(self.scored, self.raw, self.man, sampling="stratified")
        self.assertTrue((a.gold_excerpt != "").all())


class TestProtectedWrite(unittest.TestCase):
    def test_does_not_overwrite_filled_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            pd.DataFrame({"k": ["1"], "label": ["đã điền"]}).to_csv(p, index=False)
            new = pd.DataFrame({"k": ["1"], "label": [""]})
            out = ev.write_protected(new, p, ["label"])
            self.assertEqual(out.name, "x.auto.csv")
            self.assertEqual(pd.read_csv(p).label[0], "đã điền")

    def test_overwrites_when_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            pd.DataFrame({"k": ["1"], "label": [""]}).to_csv(p, index=False)
            out = ev.write_protected(pd.DataFrame({"k": ["2"], "label": [""]}), p, ["label"])
            self.assertEqual(out, p)
            self.assertEqual(pd.read_csv(p, dtype=str).k[0], "2")


class TestSubsets(unittest.TestCase):
    def test_subset_ids_from_flags(self):
        chk = pd.DataFrame({"question_id": ["a", "b", "c", "d"],
                            "in_pilot_validated": [True, False, False, False],
                            "auto_clean": [True, True, False, False],
                            "counterfactual_has_answer": [False, False, True, False]})
        run = {"a", "b", "c", "d"}
        self.assertEqual(sens.subset_ids(chk, "all", run), ["a", "b", "c", "d"])
        self.assertEqual(sens.subset_ids(chk, "exclude_pilot_validated", run), ["b", "c", "d"])
        self.assertEqual(sens.subset_ids(chk, "auto_clean", run), ["a", "b"])
        self.assertEqual(sens.subset_ids(chk, "cf_no_answer", run), ["a", "b", "d"])
        self.assertEqual(sens.subset_ids(chk, "pilot_validated", run), ["a"])
        self.assertEqual(sens.subset_ids(chk, "auto_clean", {"a"}), ["a"])      # chỉ lấy câu có trong run


if __name__ == "__main__":
    unittest.main()

