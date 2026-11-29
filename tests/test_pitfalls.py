from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import create_app


URL = "/api/pitfalls"


class PitfallTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "study.db"
        self.client = TestClient(create_app(db_path=self.path))
        self.addCleanup(self.client.close)

    def test_cards_persist_across_app_instances_and_can_be_edited_and_deleted(self):
        self.assertEqual(self.client.get(URL).json(), {"items": []})
        reply = self.client.post(URL, json={
            "title": " 条件概率方向 ", "chapter_id": "chapter-2", "wrong_example": " $P(A|B)=P(B|A)$ ",
            "right_method": " 使用贝叶斯公式 ", "pdf_page": 46,
        })
        self.assertEqual(reply.status_code, 201)
        card = reply.json()
        path = f"{URL}/{card['id']}"
        expected = {
            "id": card["id"], "title": "条件概率方向", "chapter_id": "chapter-2",
            "wrong_example": "$P(A|B)=P(B|A)$", "right_method": "使用贝叶斯公式", "reminder": "", "pdf_page": 46,
        }
        self.assertEqual(card, expected)
        with TestClient(create_app(db_path=self.path)) as reopened:
            self.assertEqual(reopened.get(URL).json(), {"items": [expected]})
            update = {"chapter_id": None, "pdf_page": None, "reminder": " 核对分母 "}
            new_card = expected | update | {"reminder": "核对分母"}
            self.assertEqual(reopened.patch(path, json=update).json(), new_card)
            self.assertEqual(reopened.patch(path, json=update).json(), new_card)

        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertEqual(self.client.patch(path, json={"title": "新标题"}).status_code, 404)
        self.assertEqual(self.client.get(URL).json(), {"items": []})

    def test_invalid_values_are_rejected_without_altering_the_card(self):
        created = self.client.post(URL, json={"title": "样本方差", "chapter_id": "chapter-6", "pdf_page": 172})
        self.assertEqual(created.status_code, 201)
        card = created.json()
        path = f"{URL}/{card['id']}"
        for invalid in ({"title": " \t "}, {"title": None}, {"chapter_id": "chapter-0"},
                        {"chapter_id": "chapter-10"}, {"pdf_page": False}, {"pdf_page": 0},
                        {"pdf_page": 307}, {"unknown": "x"}):
            with self.subTest(invalid=invalid):
                self.assertEqual(self.client.patch(path, json=invalid).status_code, 422)
                self.assertEqual(self.client.post(URL, json={"title": "新标题"} | invalid).status_code, 422)
        self.assertEqual(self.client.get(URL).json(), {"items": [card]})

    def test_environment_database_keeps_existing_schema_and_adds_pitfall_table(self):
        database = self.path.with_name("environment-study.db")
        with patch.dict("os.environ", {"HIT_DB_PATH": str(database)}):
            with TestClient(create_app()) as client:
                self.assertEqual(client.post(URL, json={"title": "提示"}).status_code, 201)
        with closing(sqlite3.connect(database)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM sessions").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT title FROM user_pitfalls").fetchone()[0], "提示")
