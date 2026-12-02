"""Persist timer controls separately from the sealed assessment store."""

from datetime import datetime, timedelta
from math import ceil
from sqlite3 import IntegrityError
from threading import RLock

from fastapi import HTTPException


ASSESSMENT_LOCK = RLock()
UNTIMED_MINUTES = 525_600
DEFAULT_MINUTES = {"exam": 120, "quiz": 15}
TABLES = {"exam": "practice_exams", "quiz": "practice_quizzes"}
NOT_FOUND = {"exam": "模拟卷不存在。", "quiz": "微测卷不存在。"}


def initialize_assessment_timers(store):
    with store._connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS assessment_timers (
                kind TEXT NOT NULL CHECK (kind IN ('exam', 'quiz')),
                assessment_id TEXT NOT NULL,
                duration_minutes INTEGER NOT NULL,
                untimed INTEGER NOT NULL DEFAULT 0 CHECK (untimed IN (0, 1)),
                paused INTEGER NOT NULL DEFAULT 0 CHECK (paused IN (0, 1)),
                paused_at TEXT,
                remaining_seconds INTEGER,
                total_paused_seconds INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (kind, assessment_id)
            )
        """)
        # Grading already writes status in a transaction. Finalize the paused timer in that same write.
        for kind, table in TABLES.items():
            connection.execute(f"""
                CREATE TRIGGER IF NOT EXISTS finish_{kind}_timer AFTER UPDATE OF status ON {table}
                WHEN OLD.status = 'active' AND NEW.status <> 'active'
                BEGIN
                    UPDATE {table} SET deadline_at = (
                        SELECT strftime('%Y-%m-%dT%H:%M:%S', substr(NEW.submitted_at, 1, 19),
                                        '+' || remaining_seconds || ' seconds') || substr(NEW.submitted_at, 20)
                        FROM assessment_timers WHERE kind = '{kind}' AND assessment_id = NEW.id
                    ) WHERE id = NEW.id AND EXISTS (
                        SELECT 1 FROM assessment_timers WHERE kind = '{kind}' AND assessment_id = NEW.id AND paused = 1
                    );
                    UPDATE assessment_timers SET paused = 0, paused_at = NULL, remaining_seconds = NULL,
                        total_paused_seconds = total_paused_seconds + MAX(0,
                            unixepoch(substr(NEW.submitted_at, 1, 19)) - unixepoch(substr(paused_at, 1, 19))
                            - (substr(NEW.submitted_at, 21, 6) < substr(paused_at, 21, 6))),
                        updated_at = NEW.submitted_at
                    WHERE kind = '{kind}' AND assessment_id = NEW.id AND paused = 1;
                END
            """)
            connection.execute(f"""
                CREATE TRIGGER IF NOT EXISTS block_{kind}_draft_while_paused BEFORE UPDATE OF responses ON {table}
                WHEN NEW.status = 'active' AND EXISTS (
                    SELECT 1 FROM assessment_timers WHERE kind = '{kind}' AND assessment_id = NEW.id AND paused = 1
                )
                BEGIN
                    SELECT RAISE(ABORT, 'assessment_timer_paused');
                END
            """)


def timer_row(connection, kind, assessment_id):
    return connection.execute(
        "SELECT * FROM assessment_timers WHERE kind = ? AND assessment_id = ?", (kind, assessment_id),
    ).fetchone()


def _fallback_duration(kind, assessment):
    span = datetime.fromisoformat(assessment["deadline_at"]) - datetime.fromisoformat(assessment["started_at"])
    duration = int(span.total_seconds() // 60)
    return (DEFAULT_MINUTES[kind], True) if duration == UNTIMED_MINUTES else (max(1, duration), False)


def timer_fields(kind, assessment, timer, now):
    duration, untimed = _fallback_duration(kind, assessment) if timer is None else (
        timer["duration_minutes"], bool(timer["untimed"]),
    )
    active = assessment["status"] == "active"
    paused = active and timer is not None and bool(timer["paused"])
    remaining = None
    if paused:
        remaining = timer["remaining_seconds"]
    elif active and not untimed:
        remaining = max(0, ceil((datetime.fromisoformat(assessment["deadline_at"]) - now).total_seconds()))
    return {"duration_minutes": duration, "untimed": untimed, "paused": paused, "remaining_seconds": remaining}


def timer_label(assessment):
    return "不限时" if assessment["untimed"] else f"限时 {assessment['duration_minutes']} 分钟"


def register_timer(store, kind, assessment_id, duration, untimed):
    with store._connection() as connection:
        connection.execute("""INSERT INTO assessment_timers
            (kind, assessment_id, duration_minutes, untimed, updated_at) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (kind, assessment_id) DO NOTHING""",
                           (kind, assessment_id, duration, int(untimed), store._timestamp()))


def annotate_timers(store, kind, assessments):
    with store._connection() as connection:
        timers = {row["assessment_id"]: row for row in connection.execute(
            f"""SELECT timer.*, assessment.deadline_at AS persisted_deadline
                FROM assessment_timers AS timer JOIN {TABLES[kind]} AS assessment ON assessment.id = timer.assessment_id
                WHERE timer.kind = ?""", (kind,),
        )}
    now = store.clock()
    annotated = []
    for row in assessments:
        timer = timers.get(row["id"])
        if timer is not None:
            row = row | {"deadline_at": timer["persisted_deadline"]}
        annotated.append(row | timer_fields(kind, row, timer, now))
    return annotated


def protect_deadlines(store, kind=None, assessment_id=None):
    """The sealed Store still relies on deadlines to exclude conflicting active assessments."""
    now = store._timestamp()
    horizon = (datetime.fromisoformat(now) + timedelta(minutes=UNTIMED_MINUTES)).isoformat(timespec="microseconds")
    with store._connection() as connection:
        kinds = (kind,) if kind else TABLES
        for current in kinds:
            connection.execute(f"""UPDATE {TABLES[current]} SET deadline_at = ?
                WHERE status = 'active' AND deadline_at <= ? AND (? IS NULL OR id = ?)
                    AND id IN (SELECT assessment_id FROM assessment_timers
                               WHERE kind = ? AND (untimed = 1 OR paused = 1))""",
                               (horizon, now, assessment_id, assessment_id, current))


def reject_paused_draft(connection, kind, assessment_id, *, responses, submit):
    if responses is not None and not submit:
        timer = timer_row(connection, kind, assessment_id)
        if timer is not None and timer["paused"]:
            raise HTTPException(409, "考试已暂停，请先继续计时再作答。")


def access_timed_assessment(access, assessment_id, score, *, responses, submit):
    try:
        return access(assessment_id, score, responses=responses, submit=submit)
    except IntegrityError as error:
        if str(error) == "assessment_timer_paused":
            raise HTTPException(409, "考试已暂停，请先继续计时再作答。") from error
        raise


def abort_assessment(store, kind, assessment_id):
    table = TABLES[kind]
    with ASSESSMENT_LOCK, store._connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        assessment = connection.execute(f"SELECT id, status, started_at, deadline_at FROM {table} WHERE id = ?",
                                        (assessment_id,)).fetchone()
        if assessment is None:
            raise HTTPException(404, NOT_FOUND[kind])
        if assessment["status"] != "active":
            raise HTTPException(409, "已交卷的记录不能取消")

        timer = timer_row(connection, kind, assessment_id)
        timing = timer_fields(kind, assessment, timer, store.clock())
        # Paper exams remain active after the deadline so users can scan, grade or abandon them.
        paper = kind == "exam" and connection.execute(
            "SELECT 1 FROM exam_handwritten_submissions WHERE exam_id = ? AND enabled = 1", (assessment_id,),
        ).fetchone() is not None
        if not paper and not timing["paused"] and timing["remaining_seconds"] == 0:
            raise HTTPException(409, "已交卷的记录不能取消")

        if kind == "exam":
            connection.execute("DELETE FROM exam_handwritten_submissions WHERE exam_id = ?", (assessment_id,))
        connection.execute("DELETE FROM assessment_timers WHERE kind = ? AND assessment_id = ?", (kind, assessment_id))
        connection.execute(f"DELETE FROM {table} WHERE id = ?", (assessment_id,))


def change_timer(store, kind, assessment_id, *, pause):
    table = TABLES[kind]
    with store._connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        assessment = connection.execute(f"SELECT id, status, started_at, deadline_at FROM {table} WHERE id = ?",
                                        (assessment_id,)).fetchone()
        if assessment is None:
            raise HTTPException(404, NOT_FOUND[kind])
        if assessment["status"] != "active":
            raise HTTPException(409, "仅进行中的考试可以暂停或继续。")
        timer = timer_row(connection, kind, assessment_id)
        now_text = store._timestamp()
        now = datetime.fromisoformat(now_text)
        fields = timer_fields(kind, assessment, timer, now)
        if fields["untimed"]:
            raise HTTPException(409, "不限时练习无需暂停或继续计时。")
        if pause:
            if fields["paused"]:
                raise HTTPException(409, "考试已经暂停。")
            if fields["remaining_seconds"] <= 0:
                raise HTTPException(409, "考试计时已结束。")
            connection.execute("""INSERT INTO assessment_timers
                (kind, assessment_id, duration_minutes, paused, paused_at, remaining_seconds, updated_at)
                VALUES (?, ?, ?, 1, ?, ?, ?) ON CONFLICT (kind, assessment_id) DO UPDATE SET
                paused = 1, paused_at = excluded.paused_at, remaining_seconds = excluded.remaining_seconds,
                updated_at = excluded.updated_at""",
                               (kind, assessment_id, fields["duration_minutes"], now_text,
                                fields["remaining_seconds"], now_text))
            deadline = now + timedelta(minutes=UNTIMED_MINUTES)
        else:
            if not fields["paused"]:
                raise HTTPException(409, "考试尚未暂停。")
            deadline = now + timedelta(seconds=fields["remaining_seconds"])
            elapsed = max(0, int((now - datetime.fromisoformat(timer["paused_at"])).total_seconds()))
            connection.execute("""UPDATE assessment_timers SET paused = 0, paused_at = NULL, remaining_seconds = NULL,
                total_paused_seconds = total_paused_seconds + ?, updated_at = ? WHERE kind = ? AND assessment_id = ?""",
                               (elapsed, now_text, kind, assessment_id))
        connection.execute(f"UPDATE {table} SET deadline_at = ? WHERE id = ?",
                           (deadline.isoformat(timespec="microseconds"), assessment_id))
