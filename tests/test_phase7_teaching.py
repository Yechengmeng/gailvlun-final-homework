import unittest

from backend.exam_questions import generate_exam


class MockExamReviewTests(unittest.TestCase):
    def test_approved_screening_and_uniform_support(self):
        screening = generate_exam(1)[10]
        self.assertIn("不做第二次实际检测", screening["stem"])
        self.assertEqual(screening["steps"][-1]["expected"], "1/3")
        estimation = generate_exam(6017)[14]
        self.assertIn("(0,θ]", estimation["stem"])
        self.assertIn("右端点处为 1/θ", estimation["stem"])
        self.assertEqual(estimation["steps"][-1]["expected"], "10")
