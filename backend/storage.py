"""SQLite persistence for learning sessions, evidence, and independent attempts."""

from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Callable
from uuid import uuid4

from backend.tools.mastery import (
    build_review_queue,
    is_high_confidence_wrong,
    summarize_calibration,
    summarize_mastery,
)


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    run_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    arguments TEXT NOT NULL,
    output TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    tokens TEXT NOT NULL,
    revision TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_session_run ON traces(session_id, run_id, id);
CREATE TABLE IF NOT EXISTS diagnoses (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (session_id, run_id)
);
CREATE TABLE IF NOT EXISTS hint_progress (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    run_id TEXT NOT NULL,
    level INTEGER NOT NULL CHECK (level BETWEEN 0 AND 4),
    PRIMARY KEY (session_id, run_id)
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    run_id TEXT NOT NULL,
    knowledge_id TEXT NOT NULL,
    correct INTEGER CHECK (correct IN (0, 1)),
    used_hint INTEGER NOT NULL CHECK (used_hint IN (0, 1)),
    confidence REAL CHECK (confidence BETWEEN 0 AND 1),
    step_results TEXT NOT NULL,
    wrong_causes TEXT NOT NULL,
    answer TEXT NOT NULL,
    variant_id TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (session_id, run_id)
);
CREATE TABLE IF NOT EXISTS mastery (
    knowledge_id TEXT PRIMARY KEY,
    alpha INTEGER NOT NULL,
    beta INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS practice_quizzes (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('active', 'submitted', 'expired')),
    started_at TEXT NOT NULL,
    deadline_at TEXT NOT NULL,
    submitted_at TEXT,
    points INTEGER,
    max_points INTEGER NOT NULL,
    question_count INTEGER NOT NULL,
    questions TEXT NOT NULL,
    responses TEXT NOT NULL,
    results TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS practice_exams (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('active', 'submitted', 'expired')),
    started_at TEXT NOT NULL,
    deadline_at TEXT NOT NULL,
    submitted_at TEXT,
    points INTEGER,
    max_points INTEGER NOT NULL,
    question_count INTEGER NOT NULL,
    questions TEXT NOT NULL,
    responses TEXT NOT NULL,
    results TEXT NOT NULL,
    seed INTEGER NOT NULL
);
"""


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _decode_row(row: sqlite3.Row, *json_columns: str) -> dict:
    result = dict(row)
    for column in json_columns:
        result[column] = json.loads(result[column])
    return result


def _decode_attempt(row: sqlite3.Row) -> dict:
    result = _decode_row(row, "step_results", "wrong_causes", "answer")
    result["correct"] = None if result["correct"] is None else bool(result["correct"])
    result["used_hint"] = bool(result["used_hint"])
    result["independent"] = not result["used_hint"] and result["correct"] is not None
    result["high_confidence_wrong"] = result["independent"] and is_high_confidence_wrong(
        result["correct"], result["confidence"],
    )
    return result


class ActiveAssessmentError(Exception):
    """A different timed assessment is already in progress."""


class Store:
    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        with self._connection() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def _timestamp(self) -> str:
        return self.clock().astimezone(timezone.utc).isoformat(timespec="microseconds")

    def create_session(self, mode: str) -> dict:
        session = {"id": uuid4().hex, "mode": mode, "created_at": self._timestamp()}
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO sessions (id, mode, created_at) VALUES (:id, :mode, :created_at)", session,
            )
        return session

    def get_session(self, session_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ? AND mode != 'practice'", (session_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_session_mode(self, session_id: str, mode: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "UPDATE sessions SET mode = ? WHERE id = ? AND mode != 'practice' RETURNING *", (mode, session_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_sessions(self) -> list[dict]:
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(
                "SELECT * FROM sessions WHERE mode != 'practice' ORDER BY created_at DESC, rowid DESC",
            )]

    def add_message(self, session_id: str, role: str, content) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?) RETURNING *",
                (session_id, role, _encode(content), self._timestamp()),
            ).fetchone()
        return _decode_row(row, "content")

    def get_messages(self, session_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,))
            return [_decode_row(row, "content") for row in rows]

    def add_trace(
        self, session_id: str, run_id: str, mode: str, actor: str, event: str,
        arguments, output, duration_ms: float, tokens=None, revision=None,
    ) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                """INSERT INTO traces (
                    session_id, run_id, mode, actor, event, arguments, output, duration_ms, tokens, revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (session_id, run_id, mode, actor, event, _encode(arguments), _encode(output), duration_ms,
                 _encode(tokens), _encode(revision), self._timestamp()),
            ).fetchone()
        return _decode_row(row, "arguments", "output", "tokens", "revision")

    def get_trace(self, session_id: str, run_id: str | None = None) -> list[dict]:
        query = "SELECT * FROM traces WHERE session_id = ?"
        parameters = (session_id,)
        if run_id is not None:
            query += " AND run_id = ?"
            parameters += (run_id,)
        with self._connection() as connection:
            rows = connection.execute(f"{query} ORDER BY id", parameters)
            return [_decode_row(row, "arguments", "output", "tokens", "revision") for row in rows]

    def save_diagnosis(self, session_id: str, run_id: str, payload: dict) -> dict:
        encoded = _encode(payload)
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO diagnoses (session_id, run_id, payload) VALUES (?, ?, ?)
                ON CONFLICT (session_id, run_id) DO UPDATE SET payload = excluded.payload""",
                (session_id, run_id, encoded),
            )
        return json.loads(encoded)

    def get_diagnosis(self, session_id: str, run_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM diagnoses WHERE session_id = ? AND run_id = ?", (session_id, run_id),
            ).fetchone()
        return json.loads(row["payload"]) if row is not None else None

    def get_hint_level(self, session_id: str, run_id: str) -> int:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT level FROM hint_progress WHERE session_id = ? AND run_id = ?", (session_id, run_id),
            ).fetchone()
        return row["level"] if row is not None else 0

    def advance_hint(self, session_id: str, run_id: str) -> int:
        with self._connection() as connection:
            row = connection.execute(
                """INSERT INTO hint_progress (session_id, run_id, level) VALUES (?, ?, 1)
                ON CONFLICT (session_id, run_id) DO UPDATE SET level = MIN(hint_progress.level + 1, 4)
                RETURNING level""",
                (session_id, run_id),
            ).fetchone()
        return row["level"]

    def record_attempt(
        self, session_id: str, run_id: str, knowledge_id: str, correct: bool | None, used_hint: bool,
        confidence: float | None, step_results: list, wrong_causes: list, *, answer=None,
        variant_id: str | None = None,
    ) -> dict:
        with self._connection() as connection:
            return self._record_attempt(
                connection, session_id, run_id, knowledge_id, correct, used_hint, confidence,
                step_results, wrong_causes, answer=answer, variant_id=variant_id, created_at=self._timestamp(),
            )

    def _record_attempt(
        self, connection, session_id, run_id, knowledge_id, correct, used_hint,
        confidence, step_results, wrong_causes, *, answer, variant_id, created_at,
    ) -> dict:
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        row = connection.execute(
            """INSERT INTO attempts (
                session_id, run_id, knowledge_id, correct, used_hint, confidence,
                step_results, wrong_causes, answer, variant_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (session_id, run_id) DO NOTHING RETURNING *""",
            (session_id, run_id, knowledge_id, correct, used_hint, confidence, _encode(step_results),
             _encode(wrong_causes), _encode(answer), variant_id, created_at),
        ).fetchone()
        if row is None:
            row = connection.execute(
                "SELECT * FROM attempts WHERE session_id = ? AND run_id = ?", (session_id, run_id),
            ).fetchone()
        elif correct is not None and not used_hint:
            right = int(correct)
            connection.execute(
                """INSERT INTO mastery (knowledge_id, alpha, beta) VALUES (?, ?, ?)
                ON CONFLICT (knowledge_id) DO UPDATE SET
                alpha = mastery.alpha + excluded.alpha - 1,
                beta = mastery.beta + excluded.beta - 1""",
                (knowledge_id, 1 + right, 2 - right),
            )
        return _decode_attempt(row)

    def get_attempt(self, session_id: str, run_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM attempts WHERE session_id = ? AND run_id = ?", (session_id, run_id),
            ).fetchone()
        return _decode_attempt(row) if row is not None else None

    def get_attempts(self, session_id: str | None = None) -> list[dict]:
        query = "SELECT * FROM attempts"
        parameters = ()
        if session_id is not None:
            query += " WHERE session_id = ?"
            parameters = (session_id,)
        with self._connection() as connection:
            rows = connection.execute(f"{query} ORDER BY created_at, id", parameters)
            return [_decode_attempt(row) for row in rows]

    def get_mastery(self, knowledge_id: str | None = None) -> dict | list[dict]:
        with self._connection() as connection:
            if knowledge_id is not None:
                row = connection.execute("SELECT * FROM mastery WHERE knowledge_id = ?", (knowledge_id,)).fetchone()
                return summarize_mastery(**dict(row)) if row is not None else summarize_mastery(knowledge_id)
            return [summarize_mastery(**dict(row)) for row in connection.execute("SELECT * FROM mastery ORDER BY knowledge_id")]

    def get_calibration(self) -> dict:
        return summarize_calibration(self.get_attempts())

    def get_review_queue(self) -> list[dict]:
        return build_review_queue(self.get_attempts(), self.clock())

    def start_quiz(self, questions: list[dict], minutes: int) -> tuple[dict, bool]:
        return self._start_practice(questions, minutes)

    def start_exam(self, questions: list[dict], minutes: int, seed: int) -> tuple[dict, bool]:
        return self._start_practice(questions, minutes, exam_seed=seed)

    def _start_practice(self, questions, minutes, *, exam_seed=None):
        table = "practice_quizzes" if exam_seed is None else "practice_exams"
        other = "practice_exams" if exam_seed is None else "practice_quizzes"
        seed_column, seed_value = ("", "") if exam_seed is None else (", seed", ", :seed")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            started_at = self._timestamp()
            row = connection.execute(
                f"SELECT * FROM {table} WHERE status = 'active' AND deadline_at > ?", (started_at,),
            ).fetchone()
            if row is not None:
                return _decode_row(row, "questions", "responses", "results"), False
            if connection.execute(
                f"SELECT 1 FROM {other} WHERE status = 'active' AND deadline_at > ?", (started_at,),
            ).fetchone() is not None:
                raise ActiveAssessmentError()
            deadline_at = (datetime.fromisoformat(started_at) + timedelta(minutes=minutes)).isoformat(timespec="microseconds")
            row = connection.execute(
                f"""INSERT INTO {table} (id, status, started_at, deadline_at, max_points,
                    question_count, questions, responses, results{seed_column})
                VALUES (:id, 'active', :start, :deadline, :points, :count, :questions, :responses, 'null'{seed_value})
                RETURNING *""",
                {"id": uuid4().hex, "start": started_at, "deadline": deadline_at,
                 "points": sum(question["max_points"] for question in questions), "count": len(questions),
                 "questions": _encode(questions), "responses": "{}", "seed": exam_seed},
            ).fetchone()
            return _decode_row(row, "questions", "responses", "results"), True

    def list_quizzes(self) -> list[dict]:
        return self._list_practice()

    def list_exams(self) -> list[dict]:
        return self._list_practice(exam=True)

    def _list_practice(self, *, exam=False):
        table = "practice_exams" if exam else "practice_quizzes"
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(
                f"""SELECT id, status, started_at, deadline_at, submitted_at, points, max_points, question_count
                FROM {table} ORDER BY started_at DESC, rowid DESC""",
            )]

    def access_quiz(self, quiz_id: str, evaluate, *, responses=None, submit=False) -> dict | None:
        return self._access_practice(quiz_id, evaluate, responses=responses, submit=submit)

    def access_exam(self, exam_id: str, evaluate, *, responses=None, submit=False) -> dict | None:
        return self._access_practice(exam_id, evaluate, responses=responses, submit=submit, exam=True)

    def _access_practice(self, quiz_id, evaluate, *, responses=None, submit=False, exam=False):
        table = "practice_exams" if exam else "practice_quizzes"
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (quiz_id,)).fetchone()
            if row is None:
                return None
            quiz = _decode_row(row, "questions", "responses", "results")
            now = self._timestamp()
            expired = now >= quiz["deadline_at"]
            if quiz["status"] != "active" or (responses is None and not expired):
                return quiz | {"server_now": now}

            answers = quiz["responses"]
            if not expired:
                for question_id, updates in responses.items():
                    saved = answers.get(question_id, {})
                    answers[question_id] = saved | updates | {
                        "answers": saved.get("answers", {}) | updates.get("answers", {}),
                    }
            results, attempts = evaluate(quiz["questions"], answers, require_confidence=submit and not expired)
            quiz["responses"] = answers
            if expired or submit:
                submitted_at = quiz["deadline_at"] if expired else now
                # Practice attempts use the existing learning-event table without adding a dialogue session to the UI.
                connection.execute(
                    "INSERT INTO sessions (id, mode, created_at) VALUES (?, 'practice', ?)",
                    (quiz_id, quiz["started_at"]),
                )
                for attempt in attempts:
                    self._record_attempt(connection, quiz_id, used_hint=False, created_at=submitted_at, **attempt)
                quiz.update(status="expired" if expired else "submitted", submitted_at=submitted_at,
                            results=results, points=sum(result["points"] for result in results))
            connection.execute(
                f"""UPDATE {table} SET status = ?, submitted_at = ?, points = ?, responses = ?, results = ?
                WHERE id = ?""",
                (quiz["status"], quiz["submitted_at"], quiz["points"], _encode(quiz["responses"]),
                 _encode(quiz["results"]), quiz_id),
            )
            return quiz | {"server_now": now}

