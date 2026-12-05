"""Unit test metric EM/F1. Chạy: python -m pytest code/test_metrics.py -q
(hoặc python code/test_metrics.py)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import normalize_answer, score_against_refs, token_f1  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(score_against_refs("Rome", ["Rome"]), (1.0, 1.0))

    def test_normalization(self):
        # hoa/thường, dấu câu, mạo từ, whitespace
        self.assertEqual(normalize_answer("  The   Eiffel Tower!! "), "eiffel tower")
        self.assertEqual(score_against_refs("The Rome.", ["rome"]), (1.0, 1.0))

    def test_completely_different(self):
        self.assertEqual(score_against_refs("Paris", ["Rome"]), (0.0, 0.0))

    def test_partial_match(self):
        em, f1 = score_against_refs("Barack Obama", ["Barack Hussein Obama"])
        self.assertEqual(em, 0.0)
        self.assertAlmostEqual(f1, 0.8)          # P=1, R=2/3 -> F1=0.8

    def test_multiple_references_take_max(self):
        em, f1 = score_against_refs("USA", ["United States", "USA", "America"])
        self.assertEqual((em, f1), (1.0, 1.0))
        em, f1 = score_against_refs("New York City", ["Boston", "New York"])
        self.assertEqual(em, 0.0)
        self.assertAlmostEqual(f1, 0.8)          # chọn reference tốt nhất

    def test_empty_output(self):
        self.assertEqual(score_against_refs("", ["Rome"]), (0.0, 0.0))
        self.assertEqual(score_against_refs("   ", ["Rome"]), (0.0, 0.0))

    def test_punctuation_only_output(self):
        self.assertEqual(score_against_refs("...", ["Rome"]), (0.0, 0.0))

    def test_none_string_is_a_real_answer(self):
        # "None" là output hợp lệ của model, không phải NaN
        self.assertEqual(score_against_refs("None", ["none"]), (1.0, 1.0))

    def test_repeated_tokens(self):
        # "x b b" vs "b b c": trùng 2 token -> P=R=2/3 -> F1=2/3 (tránh dùng "a"/"an"/"the" vì bị bỏ)
        self.assertAlmostEqual(token_f1("x b b", "b b c"), 2 / 3)
        self.assertAlmostEqual(token_f1("the b b", "b b c"), 0.8)   # "the" bị bỏ -> P=1, R=2/3


if __name__ == "__main__":
    unittest.main()