import unittest

from backend.teaching import case_hints


class TeachingReviewTests(unittest.TestCase):
    def test_two_sided_budget_question_precedes_equal_tail_instruction(self):
        for known in (True, False):
            with self.subTest(sigma_known=known):
                hints = case_hints("normal_mean_test", {"sigma_known": known, "alternative": "two-sided"})
                self.assertIn("合起来", hints[1])
                self.assertNotIn("平分", hints[1])
                self.assertIn(r"\alpha/2", hints[2])
