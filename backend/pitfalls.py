"""Personal pitfall cards in the same SQLite database as study records."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend import llm
from backend.chapter_classifier import classify_chapter, classify_entry
from backend.storage import Store


Title = Annotated[str, StringConstraints(min_length=1)]
PdfPage = Annotated[int, Field(strict=True, ge=1)]
PitfallId = Annotated[int, Path(ge=1, le=2**63 - 1)]

SCHEMA = """
CREATE TABLE IF NOT EXISTS user_pitfalls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    chapter_id TEXT,
    wrong_example TEXT NOT NULL,
    right_method TEXT NOT NULL,
    reminder TEXT NOT NULL,
    pdf_page INTEGER
)
"""


class PitfallInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: Title
    chapter_id: str | None = None
    wrong_example: str = ""
    right_method: str = ""
    reminder: str = ""
    pdf_page: PdfPage | None = None
    auto_classify: bool = False


class PitfallPatch(PitfallInput):
    title: Title = ""


class ClassifyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: Annotated[str, StringConstraints(max_length=500)] = ""
    text: Annotated[str, StringConstraints(max_length=64_000)] = ""


def build_pitfall_router(store: Store, chapters: dict[str, str], page_count: int | None, *, config: llm.LLMConfig | None = None):
    router = APIRouter(prefix="/api/pitfalls", tags=["个人错因卡"])
    with store._connection() as connection:
        connection.execute(SCHEMA)

    def validate_reference(data: PitfallInput):
        if data.chapter_id is not None and data.chapter_id not in chapters:
            raise HTTPException(422, "请选择教材第 1–9 章或留空。")
        if data.pdf_page is not None:
            if page_count is None:
                raise HTTPException(503, "教材目录文件不可用。")
            if data.pdf_page > page_count:
                raise HTTPException(422, "PDF 页序超出范围。")

    @router.post("/classify")
    def suggest_chapter(data: ClassifyInput):
        chapter, method = classify_chapter(f"{data.title}\n{data.text}", chapters, config)
        return {"chapter_id": chapter, "method": method}

    @router.get("")
    def list_pitfalls():
        with store._connection() as connection:
            items = [dict(row) for row in connection.execute("SELECT * FROM user_pitfalls ORDER BY id DESC")]
        return {"items": items}

    @router.post("", status_code=201)
    def create_pitfall(data: PitfallInput):
        validate_reference(data)
        fields = data.model_dump(exclude={"auto_classify"})
        chapter_auto = False
        if data.auto_classify and fields["chapter_id"] is None:
            fields["chapter_id"], _ = classify_entry(fields, chapters, config)
            chapter_auto = fields["chapter_id"] is not None
        with store._connection() as connection:
            row = connection.execute(
                """INSERT INTO user_pitfalls (title, chapter_id, wrong_example, right_method, reminder, pdf_page)
                VALUES (:title, :chapter_id, :wrong_example, :right_method, :reminder, :pdf_page) RETURNING *""",
                fields,
            ).fetchone()
        return dict(row) | ({"chapter_auto": chapter_auto} if "auto_classify" in data.model_fields_set else {})

    @router.patch("/{pitfall_id}")
    def update_pitfall(pitfall_id: PitfallId, data: PitfallPatch):
        validate_reference(data)
        fields = data.model_dump(exclude_unset=True, exclude={"auto_classify"})
        chapter_auto = False
        inferred_without_override = False
        if data.auto_classify and fields.get("chapter_id") is None:
            with store._connection() as connection:
                current = connection.execute("SELECT * FROM user_pitfalls WHERE id = ?", (pitfall_id,)).fetchone()
            if current is not None:
                effective = dict(current) | fields
                if effective["chapter_id"] is None:
                    chapter, _ = classify_entry(effective, chapters, config)
                    if chapter is not None:
                        inferred_without_override = "chapter_id" not in fields
                        fields["chapter_id"] = chapter
                        chapter_auto = True
        with store._connection() as connection:
            if fields:
                assignments = ", ".join("chapter_id = COALESCE(chapter_id, :chapter_id)"
                                        if field == "chapter_id" and inferred_without_override else f"{field} = :{field}"
                                        for field in fields)
                row = connection.execute(
                    f"UPDATE user_pitfalls SET {assignments} WHERE id = :id RETURNING *",
                    fields | {"id": pitfall_id},
                ).fetchone()
            else:
                row = connection.execute("SELECT * FROM user_pitfalls WHERE id = ?", (pitfall_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "这张错因卡已不存在。")
        return dict(row) | ({"chapter_auto": chapter_auto and row["chapter_id"] == fields.get("chapter_id")}
                            if "auto_classify" in data.model_fields_set else {})

    @router.delete("/{pitfall_id}", status_code=204)
    def delete_pitfall(pitfall_id: PitfallId):
        with store._connection() as connection:
            connection.execute("DELETE FROM user_pitfalls WHERE id = ?", (pitfall_id,))

    return router
