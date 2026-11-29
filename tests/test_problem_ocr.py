import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.llm import LLMConfig
from backend.main import create_app


def data_url(mime, content):
    return f"data:image/{mime};base64," + base64.b64encode(content).decode("ascii")


PNG = b"\x89PNG\r\n\x1a\nfixture"
JPEG = b"\xff\xd8\xfffixture"
URL = "/api/tools/ocr-problem"
DERIVATION_URL = "/api/tools/ocr-derivation"
PITFALL_URL = "/api/tools/ocr-pitfall"


class ProblemOCRTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "ocr.db"
        self.config = LLMConfig("https://model.invalid/v1", "private-key-for-ocr-test", "deepseek-flash")
        self.client = TestClient(create_app(db_path=self.db, config=self.config))
        self.addCleanup(self.client.close)
        make_client = patch("backend.llm.make_client")
        self.make_client = make_client.start()
        self.addCleanup(make_client.stop)
        self.complete = self.make_client.return_value.__enter__.return_value.chat.completions.create

    def transcription(self, content):
        self.complete.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def post(self, image):
        return self.client.post(URL, json={"image_data_url": image})

    def test_transcribes_png_and_jpeg_as_an_independent_model_request(self):
        text = "设 $X\\sim N(0,1)$。\n已知分位数 1.960。求 P(X>0)。[无法辨认]"
        self.transcription(f"\n{text}\n")
        for mime, image in (("png", PNG), ("jpeg", JPEG)):
            with self.subTest(mime=mime):
                url = data_url(mime, image)
                response = self.post(url)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"text": text, "source": "model_image"})
                args = self.complete.call_args.kwargs
                self.assertEqual(args["model"], "deepseek-flash")
                system, user = args["messages"]
                for instruction in ("不解答", "不补全", "[无法辨认]"):
                    self.assertIn(instruction, system["content"])
                self.assertIn({"type": "image_url", "image_url": {"url": url}}, user["content"])

    def test_invalid_data_url_magic_base64_and_length_do_not_reach_the_model(self):
        for image in ("https://example.invalid/photo.png", data_url("gif", PNG), data_url("png", JPEG),
                      "data:image/png;base64,abc", data_url("jpeg", PNG), data_url("png", PNG + b"a" * 2_100_000)):
            with self.subTest(prefix=image[:30]):
                result = self.post(image)
                self.assertEqual(result.status_code, 422)
                self.assertLess(len(result.content), 1000)
        self.make_client.assert_not_called()

    def test_no_model_returns_503(self):
        with TestClient(create_app(db_path=self.db, config=None)) as client:
            response = client.post(URL, json={"image_data_url": data_url("png", PNG)})
        self.assertEqual(response.status_code, 503)
        self.make_client.assert_not_called()

    def test_empty_or_entirely_unreadable_transcription_returns_422(self):
        for text in (None, "", " \n ", "[无法辨认]\n［无法辨认］。", "```text\n[无法辨认]\n```"):
            with self.subTest(text=text):
                self.transcription(text)
                self.assertEqual(self.post(data_url("png", PNG)).status_code, 422)

    def test_stops_at_a_printed_solution_without_removing_problem_instructions(self):
        text = "例 2.3.2\n求解 P(A|B)。\n解 方程组所需的条件已给出。"
        self.transcription(text + "\n解 以 A 表示患病事件。\nP(A|B)=0.3223。")
        response = self.post(data_url("png", PNG))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], text)

    def test_provider_failure_and_echoed_key_do_not_disclose_credentials(self):
        self.complete.side_effect = RuntimeError(f"Upstream echoed {self.config.api_key}")
        failed = self.post(data_url("png", PNG))
        self.assertEqual(failed.status_code, 502)
        self.assertNotIn(self.config.api_key, failed.text)

        self.complete.side_effect = None
        self.transcription(f"设 X 服从正态分布。{self.config.api_key}")
        succeeded = self.post(data_url("png", PNG))
        self.assertEqual(succeeded.status_code, 200)
        self.assertNotIn(self.config.api_key, succeeded.text)

    def test_derivation_preserves_mistakes_and_math_in_separate_steps(self):
        steps = [r"$P(A\mid B) = P(B\mid A)$", "[无法辨认]", r"$P(A\mid B) = 0.95$"]
        content = {"steps": ["  " + steps[0], "\n", steps[1], steps[2] + "  "]}
        self.transcription(f"```json\n{json.dumps(content, ensure_ascii=False)}\n```")
        result = self.client.post(DERIVATION_URL, json={"image_data_url": data_url("png", PNG)})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {"steps": steps, "source": "model_image"})

    def test_derivation_limits_steps_and_rejects_unreadable_results(self):
        image = {"image_data_url": data_url("jpeg", JPEG)}
        self.transcription(json.dumps({"steps": ["第 1 行"] * 65}))
        result = self.client.post(DERIVATION_URL, json=image)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["steps"], ["第 1 行"] * 64)
        self.transcription(json.dumps({"steps": ["", "[无法辨认]"]}))
        self.assertEqual(self.client.post(DERIVATION_URL, json=image).status_code, 422)

    def test_pitfall_transcription_normalizes_fields_and_limits_chapter_ids(self):
        image = {"image_data_url": data_url("png", PNG)}
        for chapter, expected in ((" chapter-2 ", "chapter-2"), (None, "chapter-2"), ("chapter-0", None), ("chapter-20", None)):
            with self.subTest(chapter=chapter):
                self.transcription(json.dumps({
                    "title": " 条件概率  ", "chapter_id": chapter, "wrong_example": " $P(A|B)=P(B|A)$ ",
                    "right_method": "", "reminder": f"  看清条件。{self.config.api_key}  ",
                }))
                result = self.client.post(PITFALL_URL, json=image)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json(), {
                    "title": "条件概率", "chapter_id": expected, "wrong_example": "$P(A|B)=P(B|A)$",
                    "right_method": "", "reminder": "看清条件。[REDACTED]", "source": "model_image",
                    "chapter_auto": expected is not None,
                })

    def test_new_ocr_routes_reuse_image_validation_and_safe_errors(self):
        image = {"image_data_url": data_url("png", PNG)}
        for route in (DERIVATION_URL, PITFALL_URL):
            with self.subTest(route=route):
                self.make_client.reset_mock()
                with TestClient(create_app(db_path=self.db, config=None)) as client:
                    self.assertEqual(client.post(route, json=image).status_code, 503)
                for invalid in (data_url("png", JPEG), data_url("png", PNG + b"a" * 2_100_000)):
                    result = self.client.post(route, json={"image_data_url": invalid})
                    self.assertEqual(result.status_code, 422)
                    self.assertLess(len(result.content), 1000)
                self.make_client.assert_not_called()

                self.complete.side_effect = RuntimeError(f"Upstream echoed {self.config.api_key}")
                failed = self.client.post(route, json=image)
                self.assertEqual(failed.status_code, 502)
                self.assertNotIn(self.config.api_key, failed.text)

                self.complete.side_effect = None
                self.transcription(f"Malformed result with {self.config.api_key}")
                malformed = self.client.post(route, json=image)
                self.assertEqual(malformed.status_code, 502)
                self.assertNotIn(self.config.api_key, malformed.text)
