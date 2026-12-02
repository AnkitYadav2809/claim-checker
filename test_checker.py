"""Run with: python3 -m unittest -v"""

import json
import unittest
from pathlib import Path

from checker import Checker, analyse, split_sentences

HERE = Path(__file__).parent
POLICY = (HERE / "cases" / "policy.txt").read_text()
CASES = json.loads((HERE / "cases" / "cases.json").read_text())


class TestCases(unittest.TestCase):
    """Every hand-written case in cases/cases.json must get its expected verdicts."""

    def test_cases(self):
        checker = Checker(POLICY)
        for case in CASES:
            with self.subTest(case=case["name"]):
                report = checker.check(case["answer"], case.get("required_facts"))
                self.assertEqual([c.verdict for c in report.claims], case["expected_claims"])
                self.assertEqual(report.overall, case["expected_overall"])
                self.assertEqual(report.missing_facts, case.get("expected_missing", []))


class TestPieces(unittest.TestCase):
    def test_sentence_split_keeps_prices_whole(self):
        self.assertEqual(split_sentences("It costs $5.99. Done!"), ["It costs $5.99.", "Done!"])

    def test_negation_and_numbers_are_tracked(self):
        t = analyse("Gift cards are not eligible after thirty days or $50.")
        self.assertTrue(t.negated)
        self.assertEqual(t.numbers, {"30", "50"})

    def test_verbatim_sentence_is_supported(self):
        report = Checker(POLICY).check("Items marked as final sale cannot be returned.")
        self.assertEqual(report.overall, "SUPPORTED")


class TestKnownWeaknesses(unittest.TestCase):
    """Answers the checker gets wrong today. Each asserts the CORRECT verdict,
    so they are marked expectedFailure. If one starts passing, unittest reports
    it as an 'unexpected success' and the marker should be removed."""

    def verdict(self, answer):
        return Checker(POLICY).check(answer).claims[0].verdict

    @unittest.expectedFailure
    def test_dropped_condition(self):
        # Policy: free only for orders over $50. Checker says SUPPORTED.
        self.assertEqual(self.verdict("Return shipping is free on every order."), "CONTRADICTED")

    @unittest.expectedFailure
    def test_invented_condition_hidden_by_true_part(self):
        # The receipt requirement is made up. Checker says SUPPORTED (0.78).
        self.assertEqual(
            self.verdict("Damaged items can be returned within 90 days of delivery, but only with a receipt."),
            "PARTIAL")

    @unittest.expectedFailure
    def test_one_word_swap(self):
        # "purchase" vs "delivery" changes when the 30 days start. Checker says SUPPORTED.
        self.assertNotEqual(
            self.verdict("You can return unused items within 30 days of purchase for a full refund."),
            "SUPPORTED")


if __name__ == "__main__":
    unittest.main()
