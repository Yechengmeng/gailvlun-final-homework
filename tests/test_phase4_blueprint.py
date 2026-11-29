"""Checks for the Shenzhen blueprint and its score accounting."""

import unittest

from scripts import build_shenzhen_blueprint as blueprint


class ShenzhenBlueprintTests(unittest.TestCase):
    def test_blueprint_reconciles_to_source_scores(self):
        data = blueprint.read_json(blueprint.OUTPUT)
        blueprint.validate_blueprint(data)
        self.assertEqual([exam["year"] for exam in data["exams"]], list(blueprint.YEARS))
        self.assertEqual(data["summary"]["years"], list(blueprint.YEARS[2:]))
        self.assertEqual(data["summary"], blueprint.summarize(data["exams"]))
        self.assertEqual([exam["declared_total"] for exam in data["exams"]], [70, 70, 100, 70, 70, 70])
        self.assertEqual([exam["question_count"] for exam in data["exams"]], [15, 15, 22, 21, 17, 17])
        self.assertEqual([data["summary"][field] for field in ("declared_points", "assessed_points", "unattributed_points")],
                         [310, 310, 0])
        self.assertEqual(next(chapter["points"] for chapter in data["summary"]["chapters"]
                              if chapter["id"] == "chapter-5"), 61)
        c4 = next(item for item in data["exams"][-1]["items"] if item["id"] == "2025-C4")
        self.assertEqual(c4["section_ids"], ["5.5", "3.4.3"])
        self.assertTrue(c4["verified"] and c4["human_review"]["confirmed"])
        f3 = next(item for item in data["exams"][0]["items"] if item["id"] == "2017-F3")
        self.assertFalse(f3["verified"])
        self.assertTrue(f3["human_review"]["confirmed"])

    def test_recall_caveats_and_page_links_are_retained(self):
        data = blueprint.read_json(blueprint.OUTPUT)
        for exam in data["exams"]:
            with self.subTest(year=exam["year"]):
                self.assertEqual(exam["source_type"] == "回忆版", exam["year"] >= 2023)
                self.assertEqual(exam["visual_check"]["page_count"], len(exam["visual_check"]["pages"]))
                for page in exam["visual_check"]["pages"]:
                    self.assertTrue(page["classify"]["read"] and page["marks"]["read"])
                for item in exam["items"]:
                    self.assertTrue(item["source_pages"])
                    self.assertNotIn("answer", item)
        self.assertTrue(data["exams"][-1]["fabricated_options"])


if __name__ == "__main__":
    unittest.main()
