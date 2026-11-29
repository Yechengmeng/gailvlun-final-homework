import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.chapter_classifier import classify_chapter
from backend.llm import LLMConfig
from backend.main import create_app


CHAPTERS = {f"chapter-{number}": f"第 {number} 章" for number in range(1, 10)}
MODEL = LLMConfig("https://example.invalid/v1", "fake-key", "deepseek-flash")


def model_reply(chapter):
    content = json.dumps({"chapter_id": chapter})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class ChapterClassifierTests(unittest.TestCase):
    def test_offline_rules_disambiguate_chapters(self):
        for number, text in (
            (1, "古典概型，互斥的两个事件不能同时发生"),
            (2, "条件概率方向写反了，检测阳性后的患病概率用贝叶斯公式"),
            (3, "无放回抽样应该用超几何分布，不能套二项分布"),
            (4, "由二维联合密度先积分求边缘分布，再求条件分布"),
            (5, "独立同分布的中心极限定理，还要算数学期望和方差"),
            (6, "样本方差分母用 n-1，抽样分布是卡方分布"),
            (7, "求正态总体均值的置信区间，总体方差未知时使用 t 分布"),
            (8, "假设检验算 p 值，p 值和拒绝域的方向不能弄反"),
            (9, "一元线性回归分析，估计回归系数和检验显著性"),
            (2, r"$P(A\mid B)=P(B\mid A)$"),
        ):
            with self.subTest(text=text):
                self.assertEqual(classify_chapter(text, CHAPTERS, None), (f"chapter-{number}", "rule"))

    def test_model_fallback_and_unknown(self):
        unknown = "第一行的负号抄错了"
        self.assertEqual(classify_chapter(unknown, CHAPTERS, None), (None, "none"))
        with patch("backend.llm.make_client") as make_client:
            complete = make_client.return_value.__enter__.return_value.chat.completions.create
            complete.return_value = model_reply("chapter-7")
            self.assertEqual(classify_chapter(unknown, CHAPTERS, MODEL), ("chapter-7", "model"))
            complete.assert_called_once()
            self.assertEqual(complete.call_args.kwargs["extra_body"], {"thinking": {"type": "disabled"}})
            self.assertIn("区间估计", complete.call_args.kwargs["messages"][0]["content"])
            for invalid in ("chapter-0", "chapter-10", None, ["chapter-2"]):
                complete.return_value = model_reply(invalid)
                self.assertEqual(classify_chapter(unknown, CHAPTERS, MODEL), (None, "none"))
            complete.side_effect = RuntimeError("test failure")
            self.assertEqual(classify_chapter(unknown, CHAPTERS, MODEL), (None, "none"))

    def test_preview_and_save_only_guess_when_requested(self):
        with TemporaryDirectory() as directory, TestClient(create_app(db_path=Path(directory) / "app.db", config=None)) as client:
            preview = client.post("/api/pitfalls/classify", json={"title": "期望和方差", "text": "数学期望 E(X)"})
            self.assertEqual(preview.json(), {"chapter_id": "chapter-5", "method": "rule"})
            for route, fields in (
                ("/api/pitfalls", {"title": "置信区间"}),
                ("/api/mistakes", {"title": "置信区间", "problem": "求均值的置信区间。"}),
            ):
                with self.subTest(route=route):
                    plain = client.post(route, json=fields)
                    self.assertEqual(plain.status_code, 201)
                    self.assertIsNone(plain.json()["chapter_id"])
                    self.assertNotIn("chapter_auto", plain.json())
                    chosen = client.post(route, json=fields | {"auto_classify": True, "chapter_id": "chapter-4"})
                    self.assertEqual(chosen.status_code, 201)
                    self.assertEqual(chosen.json()["chapter_id"], "chapter-4")
                    self.assertFalse(chosen.json()["chapter_auto"])
                    inferred = client.post(route, json=fields | {"auto_classify": True})
                    self.assertEqual(inferred.status_code, 201)
                    self.assertEqual(inferred.json()["chapter_id"], "chapter-7")
                    self.assertTrue(inferred.json()["chapter_auto"])
                    updated = client.patch(f"{route}/{plain.json()['id']}", json={"auto_classify": True})
                    self.assertEqual(updated.status_code, 200)
                    self.assertEqual(updated.json()["chapter_id"], "chapter-7")
                    self.assertTrue(updated.json()["chapter_auto"])
                    self.assertIn(updated.json()["id"], [item["id"] for item in client.get(route).json()["items"]
                                                         if item["chapter_id"] == "chapter-7"])
