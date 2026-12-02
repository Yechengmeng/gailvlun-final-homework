import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.exam import build_exam_router
from backend.exam_pdf import build_exam_pdf_router
from backend.mistakes import build_mistakes_router
from backend.pdf_export import export_document, html_document, math_text, render_pdf
from backend.storage import Store


def assert_printed(test, data):
    test.assertTrue(data.startswith(b"%PDF"))
    with fitz.open(stream=data, filetype="pdf") as document:
        test.assertGreaterEqual(len(document), 1)
        text = []
        for index, page in enumerate(document, start=1):
            test.assertAlmostEqual(page.rect.width, 595, delta=2)
            test.assertAlmostEqual(page.rect.height, 842, delta=2)
            page_text = page.get_text()
            test.assertIn(f"第{index}页/共{len(document)}页", "".join(page_text.split()))
            test.assertNotIn("$$", page_text)
            test.assertNotIn(r"\frac", page_text)
            test.assertFalse(page.get_images(), "export should remain vector text and shapes")
            text.append(page_text)
        return "\n".join(text)


class PdfExportTests(unittest.TestCase):
    def test_inline_math_and_prose_numbers_share_a_baseline(self):
        source = '原书例 2.3.2。令 A 为患病、B 为检测阳性。患病率 0.1%，灵敏度 95%，假阳性率 0.2%。'
        html = html_document('排版验证', f'<p class="math-text">{math_text(source)}</p>')
        with fitz.open(stream=render_pdf(html, 'HIT'), filetype='pdf') as document:
            spans = [span for block in document[0].get_text('dict')['blocks']
                     for line in block.get('lines', ()) for span in line['spans']]
        chapter_number = next(span for span in spans if '2.3.2' in span['text'])
        for value in ('0.1%', '95%', '0.2%'):
            span = next(item for item in spans if value in item['text'])
            self.assertEqual(span['font'], chapter_number['font'])
            self.assertAlmostEqual(span['origin'][1], chapter_number['origin'][1], delta=0.5)
        for symbol in ('A', 'B'):
            span = next(item for item in spans if item['text'] == symbol)
            self.assertIn('KaTeX', span['font'])
            self.assertAlmostEqual(span['origin'][1], chapter_number['origin'][1], delta=0.5)

    def test_offline_fallback_returns_safe_print_html_and_503_without_chromium(self):
        student = '<img src=x onerror="alert(1)"> 求 P(A|B)。'
        document = html_document("个人错题复盘手册", f'<main class="math-text">{math_text(student)}</main>')
        self.assertIn("&lt;img", document)
        self.assertNotIn('<img src=x', document)
        response = export_document(document, "HIT 概率论", "review.pdf", format="html")
        self.assertEqual(response.media_type, "text/html")
        self.assertIn(b"window.print()", response.body)
        with patch("backend.pdf_export.find_chromium", return_value=None):
            with self.assertRaises(HTTPException) as raised:
                render_pdf(document, "HIT 概率论")
        self.assertEqual(raised.exception.status_code, 503)

    def test_review_document_is_vector_a4_and_renders_all_math_delimiters(self):
        source = (r"题干：$$\frac{1}{2}$$ 行内 $\alpha$，\(x^2\)，\[y=\sqrt{2}\]。"
                  "旧格式 F_Y(y)=P(X<=sqrt(y))，学生笔记 <script>不得执行</script>。")
        with tempfile.TemporaryDirectory() as directory:
            app = FastAPI()
            app.include_router(build_mistakes_router(Store(Path(directory) / "review-tests.db"), {"chapter-2": "条件概率"}))
            with TestClient(app) as client:
                result = client.post("/api/mistakes", json={"title": "条件概率复盘", "chapter_id": "chapter-2",
                                                           "problem": source, "wrong_attempt": "方向颠倒",
                                                           "right_method": r"代码核对：$1/2$", "reminder": "先核对条件"})
                self.assertEqual(result.status_code, 201)
                preview = client.get("/api/mistakes/export/pdf?chapter_id=chapter-2&format=html")
                for css in ("paper-wrong", "paper-right", "paper-reminder", "math-text paper-conclusion"):
                    self.assertRegex(preview.text, r"class='[^']*\b" + css + r"\b")
                response = client.get("/api/mistakes/export/pdf?chapter_id=chapter-2")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-disposition"], 'attachment; filename="hit-probability-mistakes.pdf"')
                text = assert_printed(self, response.content)
        for expected in ("个人错题复盘手册", "学生笔记", "不得执行"):
            self.assertIn(expected, text)
        self.assertNotIn("sqrt", text)
        self.assertNotIn("公式暂未排版", text)

    def test_exam_paper_is_live_and_answer_is_gated_by_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            app = FastAPI()
            store = Store(Path(directory) / "pdf-tests.db")
            app.include_router(build_exam_router(store))
            app.include_router(build_exam_pdf_router(store))
            with TestClient(app) as client:
                exam = client.post("/api/practice/exams", json={"seed": 6017}).json()
                base = f"/api/practice/exams/{exam['id']}"
                paper = client.get(base + "/paper.pdf")
                self.assertEqual(paper.status_code, 200)
                self.assertIn("attachment", paper.headers["content-disposition"])
                text = assert_printed(self, paper.content)
                for expected in ("哈尔滨工业大学（深圳）", "填空题", "选择题", "解答题", "非押题预测", "6017"):
                    self.assertIn(expected, text)
                self.assertNotIn("标准答案", text)
                self.assertEqual(client.get(base + "/answer.pdf").status_code, 409)
                self.assertEqual(client.get(base + "/answer.pdf?format=html").status_code, 409)
                self.assertEqual(client.post(base + "/submit").status_code, 200)
                answer = client.get(base + "/answer.pdf")
                self.assertEqual(answer.status_code, 200)
                text = assert_printed(self, answer.content)
                for expected in ("参考答案", "按章节失分", "按错因失分", "独立抽样核对", "原书"):
                    self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
