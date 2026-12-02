import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import pymupdf
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse

from backend import llm
from backend.exam import build_exam_router
from backend.exam_pdf import build_exam_pdf_router
from backend.extended_diagnosis import extended_diagnosis_router
from backend.handwritten_exam import build_handwritten_exam_router
from backend.mistakes import build_mistakes_router
from backend.phase2_api import phase2_router
from backend.phase3_api import phase3_router
from backend.phase5_api import router as phase5_router
from backend.pitfalls import build_pitfall_router
from backend.practice import build_practice_router
from backend.problem_ocr import problem_ocr_router
from backend.storage import Store
from backend.stats_api import router as stats_router

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "[HIT教材]概率论与数理统计第三版.pdf"
TOC = ROOT / "data" / "textbook" / "toc.json"
BLUEPRINT = ROOT / "data" / "exams" / "shenzhen_blueprint.json"
RENDER_DPI = 144
render_lock = Lock()
local_routes = APIRouter()

@local_routes.get("/api/health")
def health():
    return {"status": "ok"}


@local_routes.get("/api/textbook/toc")
def textbook_toc():
    if not TOC.is_file():
        raise HTTPException(status_code=503, detail="教材目录文件不可用。")
    return json.loads(TOC.read_text(encoding="utf-8"))


@local_routes.get("/api/textbook/pages/{pdf_page}", response_class=FileResponse)
def textbook_page(pdf_page: int):
    if pdf_page < 1:
        raise HTTPException(status_code=404, detail="PDF 页序超出范围。")
    if not BOOK.is_file():
        raise HTTPException(status_code=503, detail="请将原书 PDF 放在项目根目录。")

    source = BOOK.stat()
    cache = ROOT / "data" / "cache" / f"textbook-{source.st_mtime_ns}-{source.st_size}-{RENDER_DPI}"
    image = cache / f"{pdf_page:03}.png"
    if not image.is_file():
        # PyMuPDF operations are serialized. Publish only fully written PNGs.
        with render_lock:
            if not image.is_file():
                with pymupdf.open(BOOK) as document:
                    if pdf_page > len(document):
                        raise HTTPException(status_code=404, detail="PDF 页序超出范围。")
                    png = document[pdf_page - 1].get_pixmap(dpi=RENDER_DPI, alpha=False)
                    cache.mkdir(parents=True, exist_ok=True)
                    temp = NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False)
                    temporary = Path(temp.name)
                    try:
                        with temp:
                            temp.write(png.tobytes("png"))
                        temporary.replace(image)
                    finally:
                        temporary.unlink(missing_ok=True)
    return FileResponse(image, media_type="image/png", headers={"Cache-Control": "no-cache"})


@local_routes.get("/api/practice/blueprint", response_class=FileResponse)
def shenzhen_blueprint():
    if not BLUEPRINT.is_file():
        raise HTTPException(503, "深圳卷考情蓝图文件不可用。")
    return FileResponse(BLUEPRINT, media_type="application/json")


def create_app(*, db_path: Path | str | None = None, config: llm.LLMConfig | None = None):
    store = Store(db_path or os.environ.get("HIT_DB_PATH") or ROOT / "data" / "app.db")
    toc = textbook_toc() if TOC.is_file() else {}
    chapter_ids = {f"chapter-{number}" for number in range(1, 10)}
    chapters = {chapter["id"]: chapter["title"] for chapter in toc.get("chapters", [])
                if chapter["verified"] and chapter["id"] in chapter_ids}
    application = FastAPI(title="HIT 概率论工作台", version="0.6.0")
    application.include_router(local_routes)
    application.include_router(extended_diagnosis_router(store, config))
    application.include_router(phase2_router(store, config))
    application.include_router(phase3_router(store))
    application.include_router(phase5_router)
    application.include_router(problem_ocr_router(config, chapters))
    application.include_router(build_pitfall_router(store, chapters, toc.get("page_count"), config=config))
    application.include_router(build_practice_router(store))
    application.include_router(build_exam_router(store))
    application.include_router(build_exam_pdf_router(store))
    application.include_router(build_handwritten_exam_router(store, config))
    application.include_router(build_mistakes_router(store, chapters, config=config))
    application.include_router(stats_router)

    @application.get("/api/runtime")
    def runtime():
        return {"model_available": config is not None}

    return application


app = create_app(config=llm.load_config())
