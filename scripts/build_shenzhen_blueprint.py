"""Render and independently read Shenzhen exam pages, then validate the curated blueprint."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from zipfile import ZipFile

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from backend.llm import load_config, make_client, safe_error

YEARS = (2017, 2019, 2021, 2023, 2024, 2025)
TYPES = ("填空题", "选择题", "解答题")
ZIP = ROOT / "概率论-期末真题合集-本部威海深圳.zip"
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache" / "shenzhen_exam_vision"
OUTPUT = ROOT / "data" / "exams" / "shenzhen_blueprint.json"
TOC = ROOT / "data" / "textbook" / "toc.json"

CLASSIFY = """只看片面，禁止猜测缺失内容。对哈工大深圳概率论试卷的一页建立考情索引。若本页为答案、草纸或空白，不抄答案或解题过程。若为题页，对当前页可见每题捕获题号（使用卷面编号；跨页延续标为 continuation=true）、题型（填空题/选择题/解答题）、题面印出的每题分值（或者见到 section 统一赋分，仍在 sections 记录），一句话考点、简述考法、手算难度（基础/中等/较难），以及题干直接提供的分位数类型和值。对总分、题型和每题分值逐字记录一个极短的 evidence（例如“本大题共 10 小题，每小题 2 分”）。看不清或题面没写的数填 null，禁止根据惯例倒推。不要转录选项、答案或者解题过程。只输出 JSON 对象，键 kind(题页/答案页/题答混排/草稿或空白/无法判定)，printed_total，sections(数组，对象含type,count,points,each_points,evidence)，items(数组，对象含number,type,points,continuation,topic,method,difficulty,provided_quantile,evidence)，notes(字符串数组)。"""
MARKS = """独立核对这张考试页图片的题号、分值与试卷结构。只读图中文字，不采用既往题库经验，不从总分反推分值。跳过答案、解题过程及选择题选项。只输出 JSON 对象，键 kind(题页/答案页/题答混排/草稿或空白/无法判定)，printed_total(只有印刷在页上才填)，sections(数组，对象含type,count,points,each_points,evidence，type为填空题/选择题/解答题)，items(数组，只含本页题号、题型、每题可辨分值、是否跨页延续、给定分位数类型和值和逐字极短引据，每项键 number,type,points,continuation,provided_quantile,evidence)，notes(不确定性字符串数组)。缺失/看不清填 null。若题目夹着答案，只识别题干外观，禁止采用答案内容。"""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extract_archive():
    """Decode names as recorded in DESIGN.md. Refuse paths outside data/raw."""
    raw = RAW.resolve()
    with ZipFile(ZIP) as archive:
        for entry in archive.infolist():
            name = entry.filename.encode("cp437").decode("utf-8")
            relative = PurePosixPath(name)
            if "__MACOSX" in relative.parts:
                continue
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe archive entry: {name}")
            destination = (raw / relative).resolve()
            if not destination.is_relative_to(raw):
                raise ValueError(f"Archive entry outside data/raw: {name}")
            if entry.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, destination.open("xb") as handle:
                    shutil.copyfileobj(source, handle)


def render_exam_pages():
    paths = []
    for year in YEARS:
        (source,) = (RAW / "深圳").glob(f"{year % 100:02d}-*试题*.pdf")
        with pymupdf.open(source) as document:
            for index, page in enumerate(document, 1):
                image = CACHE / str(year) / f"p{index:02d}.png"
                if not image.exists():
                    image.parent.mkdir(parents=True, exist_ok=True)
                    page.get_pixmap(dpi=144, alpha=False).save(image)
                paths.append(image)
    return paths


def recognize_page(config, image, pass_name, prompt):
    output = image.with_suffix(f".{pass_name}.json")
    if output.exists():
        return True
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    with make_client(config, timeout=100) as client:
        for _ in range(3):
            try:
                response = client.chat.completions.create(
                    model=config.model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                        ],
                    }],
                    max_tokens=9600,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
                raw = response.choices[0].message.content or ""
                start, end = raw.find("{"), raw.rfind("}")
                result = json.loads(raw[start:end + 1])
                if not isinstance(result, dict) or not isinstance(result.get("items"), list):
                    raise ValueError("Image recognition did not return a page record")
            except Exception as error:
                print(f"{image.parent.name}/{image.stem} {pass_name}: {safe_error(error, config)}", flush=True)
                continue
            write_json(output, {"model": config.model, "data": result})
            print(f"{image.parent.name}/{image.stem} {pass_name}: {result.get('kind')} ({len(result['items'])})", flush=True)
            return True
    return False


def read_all_pages(workers):
    config = load_config()
    if config is None:
        raise ValueError("Configure local .env to run visual recognition")
    paths = render_exam_pages()
    tasks = [(image, name, prompt) for name, prompt in (("classify", CLASSIFY), ("marks", MARKS)) for image in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda args: recognize_page(config, *args), tasks))
    print(f"Visual reads: {sum(results)}/{len(results)}, {len(paths)} pages", flush=True)
    return all(results)


def toc_nodes(toc):
    def walk(nodes):
        for node in nodes:
            yield node
            yield from walk(node.get("children", []))

    return {node["id"]: node for node in walk(toc["chapters"])}


def summarize(exams):
    reference = [exam for exam in exams if exam["year"] >= 2021]
    questions = {name: {"type": name, "count": 0, "points": 0} for name in TYPES}
    chapter_scores = {
        identifier: {"id": identifier, "title": node["title"], "points": 0}
        for identifier, node in toc_nodes(read_json(TOC)).items() if identifier.startswith("chapter-")
    }
    topics = {}
    rules = {}
    declared = sum(exam["declared_total"] for exam in reference if exam["declared_total"] is not None)
    for exam in reference:
        for section in exam["sections"]:
            target = questions[section["type"]]
            target["count"] += section["count"]
            target["points"] += section["points"] or 0
        for item in exam["items"]:
            if not item["verified"]:
                continue
            chapter_id = item["chapter_id"]
            if chapter_id is not None:
                chapter_scores[chapter_id]["points"] += item["points"] or 0
            for values, frequency in ((item["tags"], topics), (item["provided_quantiles"], rules)):
                for label in set(values):
                    target = frequency.setdefault(label, {"label": label, "count": 0, "years": set()})
                    target["count"] += 1
                    target["years"].add(exam["year"])

    def ranked(frequencies):
        return [record | {"years": sorted(record["years"])} for record in sorted(
            frequencies.values(), key=lambda record: (-record["count"], record["label"]),
        )]

    chapters = []
    for chapter_id in sorted(chapter_scores, key=lambda identifier: int(identifier.split("-")[-1])):
        chapter = chapter_scores[chapter_id]
        chapters.append(chapter | {"share": round(chapter["points"] / declared, 8)})
    assessed = sum(chapter["points"] for chapter in chapters)
    early = next(exam for exam in exams if exam["year"] == 2017)
    return {
        "years": [exam["year"] for exam in reference],
        "declared_points": declared,
        "assessed_points": assessed,
        "unattributed_points": declared - assessed,
        "question_types": list(questions.values()),
        "chapters": chapters,
        "frequent_topics": ranked(topics),
        "quantile_patterns": ranked(rules),
        "difference_2017": early["comparison_notes"],
        "notes": [
            "汇总覆盖 2021、2023、2024、2025 四份材料，其中后三份为考后回忆版。",
            "章节份额以卷面原始总分作分母。2021 年为 100 分，其余三份各为 70 分。每题分值只归主章，未核定章节的题分保留在未归属分数。",
            "考点频数按涵盖该标签的题计数，一题可计入多个考点。难度为分析估计。",
            "分位数统计仅计题面直接给出或明确提供表值的独立题，不从答案补录。",
        ],
    }


def validate_blueprint(data):
    """Reject misaligned chapter IDs, duplicate questions, and inconsistent score accounting."""
    nodes = toc_nodes(read_json(TOC))
    if tuple(exam["year"] for exam in data["exams"]) != YEARS:
        raise ValueError("Expected all six Shenzhen exams, in chronological order")
    for exam in data["exams"]:
        prefix = str(exam["year"])
        items = exam["items"]
        count = exam["visual_check"]["page_count"]
        if len({item["id"] for item in items}) != len(items) or exam["question_count"] != len(items):
            raise ValueError(f"{prefix}: duplicate or missing items")
        if {section["type"] for section in exam["sections"]} != set(TYPES):
            raise ValueError(f"{prefix}: wrong section types")
        page_numbers = [page["page"] for page in exam["visual_check"]["pages"]]
        if page_numbers != list(range(1, count + 1)):
            raise ValueError(f"{prefix}: incomplete visual coverage")
        if exam["accounted_points"] != sum(item["points"] or 0 for item in items):
            raise ValueError(f"{prefix}: item marks do not add up")
        if exam["declared_total"] is not None and exam["accounted_points"] > exam["declared_total"]:
            raise ValueError(f"{prefix}: accounted marks exceed declared total")
        if exam["verified"] and (exam["accounted_points"] != exam["declared_total"] or not all(item["verified"] for item in items)):
            raise ValueError(f"{prefix}: verified exam contains unresolved marks or items")
        for section in exam["sections"]:
            group = [item for item in items if item["type"] == section["type"]]
            total = sum(item["points"] or 0 for item in group)
            if len(group) != section["count"] or (section["points"] is not None and total > section["points"]):
                raise ValueError(f"{prefix}: section accounting mismatch ({section['type']})")
            if section["verified"] and (total != section["points"] or any(item["points"] is None for item in group)):
                raise ValueError(f"{prefix}: verified section has unresolved points")
        for item in items:
            chapter = item["chapter_id"]
            if chapter is not None and (not re.fullmatch(r"chapter-\d+", chapter) or chapter not in nodes):
                raise ValueError(f"{item['id']}: invalid chapter ID")
            if chapter is not None and item["chapter_title"] != nodes[chapter]["title"]:
                raise ValueError(f"{item['id']}: chapter title differs from TOC")
            if any(section not in nodes for section in item["section_ids"]):
                raise ValueError(f"{item['id']}: section ID absent from TOC")
            if not item["source_pages"] or any(page not in page_numbers for page in item["source_pages"]):
                raise ValueError(f"{item['id']}: source page is out of range")
            if not item["verified"] and not item["notes"]:
                raise ValueError(f"{item['id']}: unverified item requires an explanation")
    if data["summary"] != summarize(data["exams"]):
        raise ValueError("Reference summary differs from the per-exam records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", action="store_true", help="Render all pages and run two independent local-model image passes")
    parser.add_argument("--prepare", action="store_true", help="Extract the archive and render source pages")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent page requests for the local configured model")
    parser.add_argument("--recompute", action="store_true", help="Rebuild summary from the curated exam evidence and validate")
    args = parser.parse_args()
    if args.prepare or args.vision:
        extract_archive()
    if args.vision:
        return int(not read_all_pages(args.workers))
    if args.prepare:
        print(f"Rendered {len(render_exam_pages())} pages across {len(YEARS)} exams")
        return 0
    data = read_json(OUTPUT)
    if args.recompute:
        data["summary"] = summarize(data["exams"])
        validate_blueprint(data)
        write_json(OUTPUT, data)
    else:
        validate_blueprint(data)
    print(f"PASS: {len(data['exams'])} Shenzhen exam records and reference score accounting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
