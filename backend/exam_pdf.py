"""Printable practice exam and post-grading answer booklets."""

from collections import Counter
from html import escape
from typing import Literal

from fastapi import APIRouter, HTTPException

from backend.exam import NOTICE, _report, access_exam_for_read
from backend.exam_timer import timer_label
from backend.pdf_export import export_document, html_document, math_text
from backend.storage import Store


SCHOOL = "哈尔滨工业大学（深圳）"
PAPER_TITLE = "概率论与数理统计 模拟试题"
ANSWER_TITLE = "概率论与数理统计 模拟试题参考答案"
SECTIONS = (("fill", "一、填空题"), ("choice", "二、选择题"), ("written", "三、解答题"))

PAPER_CSS = """
.school { text-align: center; margin-bottom: 1.6mm; font-size: 14pt; letter-spacing: .03em; }
.paper-title { text-align: center; font-size: 21pt; margin-bottom: 3.5mm; }
.paper-head { position: relative; padding-left: 8mm; }
.binding { position: absolute; left: 0; top: 0; bottom: 0; width: 5mm; border-right: .7pt dashed #4b4b4b;
           font-size: 7.5pt; display: flex; align-items: center; justify-content: center;
           writing-mode: vertical-rl; letter-spacing: .18em; color: #444; }
.identity { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 4mm;
            margin: 4mm 0 3.5mm; font-size: 9pt; }
.identity label { display: flex; gap: 1.1mm; align-items: baseline; white-space: nowrap; }
.identity b { flex: 1; border-bottom: .7pt solid #555; }
.marks th, .marks td { text-align: center; padding-block: .85mm; }
.marks td { height: 7.5mm; }
.exam-intro { margin-top: 3mm; }
.exam-intro p { margin-bottom: .65mm; }
.exam-list > .item + .item { margin-top: 2.2mm; }
.item { display: grid; grid-template-columns: 7mm 1fr; gap: 1.2mm; }
.item-number { font-weight: bold; }
.blank { display: inline-block; width: 31mm; border-bottom: .7pt solid #444; }
.options { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .6mm 4mm; margin-top: .9mm; }
.points { color: #404040; font-size: 8.5pt; }
.written-prompts { display: grid; gap: .8mm; margin-top: 1.6mm; }
.written-space { min-height: 80mm; border-bottom: .65pt solid #d5d5d5; }
.answer-score { text-align: center; }
.loss-grids { display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; align-items: start; }
.loss-grids h2 { font-size: 11.5pt; }
.loss-grids th, .loss-grids td { padding: .8mm 1.4mm; font-size: 8.6pt; }
.answer-question { margin-top: 5mm; padding-top: 3.2mm; border-top: .7pt solid #919191; }
.answer-question > h3 { margin-bottom: 1.3mm; }
.answer-question h4 { margin: 2mm 0 .8mm; break-after: avoid; }
.rubric { margin-top: 2mm; }
.rubric th, .rubric td:nth-child(4) { white-space: nowrap; }
.rubric th:last-child { width: 54%; }
.ref { margin: .7mm 0 0; font-size: 8.6pt; color: #484848; }
.verification { border-left: 1.3pt solid #999; margin: 2mm 0 0; padding-left: 2mm; }
.verification p { margin-bottom: .85mm; }
"""


def _math(value, tag="span"):
    return f'<{tag} class="math-text">{math_text(value)}</{tag}>'


def _identity():
    return '<div class="identity">' + "".join(f"<label>{label}<b></b></label>" for label in ("学院", "班号", "学号", "姓名")) + "</div>"


def _options(steps):
    return "".join(
        '<div class="options">' + "".join(
            f'<div>{escape(choice["value"])}．{_math(choice["label"])}</div>' for choice in step["choices"]
        ) + '</div>'
        for step in steps if step.get("choices")
    )


def _paper_question(question):
    kind = question["kind"]
    points = question["max_points"]
    content = _math(question["stem"])
    if kind == "fill":
        content += ' <span class="blank" aria-label="填空横线"></span>'
    elif kind == "choice":
        content += " （　　）" + _options(question["steps"])
    else:
        prompts = "".join(f'<div>{index}. {_math(step["prompt"])}<span class="points">（{step["points"]} 分）</span></div>'
                          for index, step in enumerate(question["steps"], start=1))
        content += f'<div class="written-prompts">{prompts}</div><div class="written-space"></div>'
    return (f'<section class="item avoid-break"><div class="item-number">{question["number"]}.</div>'
            f'<div><span class="points">（{points} 分）</span>{content}</div></section>')


def _seed_details(exam):
    return f'卷号 {escape(exam["id"])} · 生成种子（seed）{exam["seed"]}'


def exam_paper_html(exam):
    marks = Counter()
    for question in exam["questions"]:
        marks[question["kind"]] += question["max_points"]
    headings = "".join(f'<th scope="col">{name}（{marks[kind]} 分）</th>' for kind, name in SECTIONS)
    body = [f'''<main><header class="paper-head avoid-break"><aside class="binding">装订线内请勿答题</aside>
      <div class="school">{SCHOOL}</div><h1 class="paper-title">{PAPER_TITLE}</h1>{_identity()}
      <table class="marks"><thead><tr><th scope="col">题型</th>{headings}<th scope="col">总分</th></tr></thead>
      <tbody><tr><th scope="row">得分</th><td></td><td></td><td></td><td></td></tr></tbody></table>
      <div class="exam-intro"><p><strong>闭卷 · 不使用计算器 · {timer_label(exam)} · 满分 {exam['max_points']} 分</strong></p>
      <p class="meta">{NOTICE}</p><p class="meta">{_seed_details(exam)}</p></div></header>''']
    for kind, name in SECTIONS:
        questions = [question for question in exam["questions"] if question["kind"] == kind]
        body.append(f'<section><h2>{name}（共 {len(questions)} 题，{marks[kind]} 分）</h2>'
                    '<div class="exam-list">' + "".join(map(_paper_question, questions)) + '</div></section>')
    body.append("</main>")
    return html_document(PAPER_TITLE, "".join(body), css=PAPER_CSS)


def _reference(reference):
    if not reference or reference.get("verified") is not True:
        return ""
    return f'<p class="ref">HIT 原书《{escape(reference["title"])}》印刷 P.{reference["printed_page"]}</p>'


def _verification(checks):
    if not checks:
        return ""
    rows = ['<div class="verification avoid-break"><h4>独立抽样核对</h4>']
    for check in checks:
        interval = check["wilson_95"]
        bounds = f"[{interval[0]:.6f}, {interval[1]:.6f}]" if interval is not None else "未估计"
        rows.append(f'<p>{_math(check["event"])}。解析概率 {check["analytic_probability"]:.6f}，'
                    f'模拟 95% 波动区间 {bounds}。总次数 {check["N"]}，有效样本 {check["n_eff"]}，'
                    f'{escape(check["badge"])}。</p>')
    rows.append(f'<p class="meta">{escape(checks[0]["limitation"])}</p></div>')
    return "".join(rows)


def _answer_question(question, result):
    rows = []
    for step in result["steps"]:
        answer = _math(step["answer"]) if step["answer"] else "未作答"
        rows.append(f'<tr><td>{_math(step["prompt"])}</td><td>{_math(step["expected"])}</td><td>{answer}</td>'
                    f'<td>{step["earned"]}/{step["points"]}</td><td>{_math(step["reason"])}'
                    f'{_reference(step["reference"])}</td></tr>')
    return (f'<article class="answer-question"><h3>{question["number"]}. {escape(question["title"])} '
            f'（{result["points"]}/{result["max_points"]} 分）</h3><p>{_math(question["stem"])}</p>'
            f'{_options(question["steps"])}<table class="rubric"><thead><tr>'
            '<th scope="col">评分步骤</th><th scope="col">标准答案</th><th scope="col">学生作答</th>'
            '<th scope="col">得分</th><th scope="col">评分依据</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>{_verification(result["verification"])}</article>')


def exam_answer_html(exam):
    report = _report(exam["results"])
    body = [f'''<main><header class="avoid-break">
      <div class="school">{SCHOOL}</div><h1 class="paper-title">{ANSWER_TITLE}</h1>
      <p class="answer-score">得分 <strong>{exam['points']} / {exam['max_points']}</strong></p>
      <p class="meta answer-score">{_seed_details(exam)} · {timer_label(exam)}</p><p class="meta answer-score">{NOTICE}</p></header>
      <div class="loss-grids">''']
    for key, heading in (("chapter_losses", "按章节失分"), ("cause_losses", "按错因失分")):
        rows = "".join(f'<tr><td>{escape(row["label"])}</td><td>{row["lost"]}</td></tr>' for row in report[key])
        body.append(f'<section><h2>{heading}</h2><table><thead><tr><th scope="col">项目</th><th scope="col">失分</th>'
                    f'</tr></thead><tbody>{rows or "<tr><td>无失分</td><td>0</td></tr>"}</tbody></table></section>')
    body.append('</div><h2>逐题答案与评分标准</h2>')
    for question, result in zip(exam["questions"], report["questions"], strict=True):
        body.append(_answer_question(question, result))
    body.append('</main>')
    return html_document(ANSWER_TITLE, "".join(body), css=PAPER_CSS)


def build_exam_pdf_router(store: Store):
    router = APIRouter(prefix="/api/practice/exams", tags=["模拟卷 PDF"])

    @router.get("/{exam_id}/paper.pdf")
    def paper(exam_id: str, format: Literal["pdf", "html"] = "pdf"):
        exam = access_exam_for_read(store, exam_id)
        return export_document(exam_paper_html(exam), f"{SCHOOL} · {PAPER_TITLE}",
                               f"hit-shenzhen-paper-{exam_id}.pdf", format=format)

    @router.get("/{exam_id}/answer.pdf")
    def answer(exam_id: str, format: Literal["pdf", "html"] = "pdf"):
        exam = access_exam_for_read(store, exam_id)
        if exam["status"] == "active" or exam["results"] is None:
            raise HTTPException(409, "交卷批改后可下载参考答案。")
        return export_document(exam_answer_html(exam), f"{SCHOOL} · 参考答案",
                               f"hit-shenzhen-answers-{exam_id}.pdf", format=format)

    return router
