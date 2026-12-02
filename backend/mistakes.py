"""Local notebook assembled from reviewed diagnosis and assessment records."""

from collections import defaultdict
from datetime import datetime
from html import escape
import json
import re
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend import llm
from backend.chapter_classifier import classify_entry
from backend.exam import CAUSE_LABELS
from backend.storage import Store
from backend.teaching import CASES, case_hints
from backend.tools.dual_verify import CASE_PARAMETERS
from backend.tools.mastery import is_high_confidence_wrong
from backend.tools.textbook import _verified_index


SCHEMA = """
CREATE TABLE IF NOT EXISTS mistakes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL CHECK (source_type IN ('diagnosis', 'quiz', 'exam', 'manual')),
    source_key TEXT NOT NULL,
    title TEXT NOT NULL,
    chapter_id TEXT,
    knowledge_id TEXT,
    error_tag TEXT NOT NULL DEFAULT '',
    problem TEXT NOT NULL,
    wrong_attempt TEXT NOT NULL DEFAULT '',
    right_method TEXT NOT NULL DEFAULT '',
    reminder TEXT NOT NULL DEFAULT '',
    references_json TEXT NOT NULL DEFAULT '[]',
    retest_case TEXT,
    retest_params_json TEXT,
    confidence REAL,
    was_wrong INTEGER NOT NULL DEFAULT 0,
    mastered INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (source_type, source_key)
)
"""

Source = Literal['diagnosis', 'quiz', 'exam', 'manual']
MistakeId = Annotated[int, Path(ge=1, le=2**63 - 1)]
Title = Annotated[str, StringConstraints(min_length=1, max_length=160)]
Problem = Annotated[str, StringConstraints(min_length=1, max_length=6000)]
Text = Annotated[str, StringConstraints(max_length=12000)]
RecordId = Annotated[str, StringConstraints(min_length=1, max_length=100)]
SOURCE_LABELS = {'diagnosis': '错题诊断', 'quiz': '靶向微测', 'exam': '模拟卷', 'manual': '独立录入'}
ERROR_LABELS = CAUSE_LABELS | {
    'expectation_factorization': '乘积期望拆分', 'inverse_jacobian': '换元漏乘导数绝对值',
    'transform_branches': '变量变换漏解', 'test_critical_tail': '单双侧尾部概率',
    'test_error_type': '两类检验错误', 'p_value_definition': 'p 值含义',
    'probability_bounds': '概率超出取值范围', 'chebyshev': '切比雪夫不等式',
    'variance_additivity': '线性组合方差公式误用', 'chebyshev_bound': '切比雪夫界误用',
    'probability_bound': '概率超出取值范围', 'probability_addition': '概率加法漏减交集',
    'normal_standardization': '正态标准化分母误用', 'clt_standard_error': '标准误分母漏根号',
    'modeling_event': '事件建模有误', 'integral_bounds': '积分范围有误',
    'distribution_or_param': '分布或参数选取有误', 'df_or_rejection_region': '自由度或拒绝域有误',
    'premise_violation': '适用前提有误', 'algebra_or_numeric': '计算或代数变形有误', 'notation': '推导记号有误',
}


class MistakeInput(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    title: Title
    chapter_id: Annotated[str, StringConstraints(max_length=20)] | None = None
    error_tag: Annotated[str, StringConstraints(max_length=200)] = ''
    problem: Problem
    wrong_attempt: Text = ''
    right_method: Text = ''
    reminder: Text = ''
    reference_ids: list[RecordId] = Field(default_factory=list, max_length=20)
    mastered: bool = False
    auto_classify: bool = False


class MistakePatch(MistakeInput):
    title: Title = ''
    problem: Problem = ''


class AssessmentSelection(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    source_type: Literal['quiz', 'exam']
    assessment_id: RecordId
    question_id: RecordId
    included: bool | None = None


class NotebookFilters(BaseModel):
    chapter_id: Annotated[str, StringConstraints(max_length=20)] | None = None
    status: Literal['all', 'unmastered', 'mastered'] = 'all'
    due_only: bool = False
    overconfident: bool = False
    source_type: Source | None = None
    q: Annotated[str, StringConstraints(max_length=200)] = ''


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _reference_rows(ids, index):
    return [{key: index[item_id][key] for key in ('id', 'title', 'printed_page', 'pdf_page', 'verified')}
            for item_id in dict.fromkeys(ids) if item_id in index]


def _chapter(item, chapters):
    if item:
        for label in (item.get('section_id') or item['id'], item.get('number', '')):
            number = re.search(r'(?:chapter-|^|\D)([1-9])(?:\.|$)', label)
            if number and (key := f'chapter-{number[1]}') in chapters:
                return key
    return None


def _total(connection):
    return connection.execute('SELECT COUNT(*) FROM mistakes WHERE deleted = 0').fetchone()[0]


def _insert(connection, now, fields, *, auto=False):
    values = fields | {'created_at': now, 'updated_at': now}
    column_names = ', '.join(values)
    parameters = ', '.join(f':{field}' for field in values)
    conflict = 'ON CONFLICT(source_type, source_key) DO NOTHING' if auto else ''
    return connection.execute(
        f'INSERT INTO mistakes ({column_names}) VALUES ({parameters}) {conflict} RETURNING *', values,
    ).fetchone()


def _public(row, due, index):
    item = dict(row)
    item.pop('deleted')
    stored_references = json.loads(item.pop('references_json'))
    item['references'] = _reference_rows((reference['id'] for reference in stored_references), index)
    params = item.pop('retest_params_json')
    item['retest_params'] = json.loads(params) if params else None
    item['mastered'] = bool(item['mastered'])
    item['due_review'] = not item['mastered'] and item['knowledge_id'] in due
    item['high_confidence_wrong'] = is_high_confidence_wrong(not item.pop('was_wrong'), item['confidence'])
    return item


def _answer_text(value):
    if isinstance(value, bool):
        return '是' if value else '否'
    return str(value) if value is not None and value != '' else '未作答'


def _format_diagnosis_solution(verification, case, first, reference):
    if case and verification:
        analytic = verification.get('analytic_answer', {})
        parameters = verification['parameters']
        hints = case_hints(case, parameters)
        if ((case == 'ci_7_2_2' and parameters.get('critical') != 't')
                or (case == 'normal_mean_test' and parameters.get('rule') == 'wrong_tail')):
            return hints[-1]
        if 'expected_variance_n_minus_1' in analytic:
            unbiased = analytic['expected_variance_n_minus_1']
            with_n = analytic['expected_variance_n']
            return f'{hints[-1]}\n代码核对：分母用 $n-1$ 时方差估计的期望为 ${unbiased:g}$，用 $n$ 时约为 ${with_n:.6g}$。'
        summary = ''
        if 'interval' in analytic:
            lo, hi = analytic['interval']
            return f'{hints[-1]}\n代码核对：置信区间约为 $({lo:.6g}, {hi:.6g})$。'
        elif 'exact_probability' in analytic:
            summary = f'，精确概率为 ${analytic["exact_probability"]}$'
        elif verification.get('analytic_probability') is not None:
            summary = f'，解析概率约为 ${verification["analytic_probability"]:.6g}$'
        return f'{hints[-1]}\n代码核对：{verification.get("event", "题目所问事件")}{summary}。'
    if reference and reference.get('conditions'):
        return '\n'.join(reference['conditions'])
    return first.get('reason', '') if first else ''


def _diagnosis_fields(record, index, chapters):
    diagnosis = json.loads(record['payload'])
    audit = diagnosis.get('audit', {})
    audit_steps = audit.get('steps', [])
    issue = next((step for step in audit_steps if step.get('status') == 'red' and step['line'] == audit.get('first_error_line')), None)
    if issue is None:
        issue = next((step for status in ('red', 'yellow') for step in audit_steps if step.get('status') == status), None)
    failed_retest = record['correct'] == 0
    if not issue and not failed_retest:
        return None

    textbook = diagnosis.get('textbook') or {}
    knowledge = diagnosis.get('knowledge_id')
    ref_rows = [textbook.get('case_reference'), *textbook.get('matches', [])]
    ids = [item['id'] for item in ref_rows if item and item.get('verified') is True]
    references = _reference_rows([*ids, knowledge], index)
    reference = index.get(knowledge) or (index[references[0]['id']] if references else None)
    case = diagnosis.get('case') if diagnosis.get('case') in CASES else None
    verification = diagnosis.get('_verification')
    problem = record['problem'] or diagnosis.get('problem') or ''
    chapter = _chapter(reference, chapters)
    if issue:
        wrong = f"第 {issue['line']} 行：{issue.get('text') or '此步缺少可核对的公式。'}"
        reason = issue.get('reason', '')
        tag = ERROR_LABELS.get(issue.get('error_code'), '缺少前提' if issue['status'] == 'yellow' else '推导有误')
        right = _format_diagnosis_solution(verification, case, issue, reference)
        if not case and issue.get('audit_source') in ('extended_symbolic', 'model_assisted'):
            conclusions = dict.fromkeys(step['code_conclusion'] for step in audit_steps
                                        if step.get('audit_source') in ('extended_symbolic', 'model_assisted') and step.get('code_conclusion'))
            if conclusions:
                right = '\n'.join(text if text.startswith('代码核对：') else f'代码核对：{text}' for text in conclusions)
            classified, _ = classify_entry({'problem': problem, 'title': issue.get('textbook_query'), 'right_method': right,
                                             'error_tag': tag}, chapters, None)
            chapter = classified or chapter
    else:
        problem = (diagnosis.get('variant') or {}).get('prompt', problem)
        fields = {field['id']: field for field in (diagnosis.get('variant') or {}).get('fields', [])}
        wrong_lines, right_lines = [], []
        answers = json.loads(record['answer'])
        for step in json.loads(record['step_results']):
            field = fields.get(step['id'], {})
            choices = field.get('choices', {})
            title = field.get('label', step['id'])
            given = answers.get(step['id'])
            expected = step.get('expected')
            wrong_lines.append(f'{title}：{_answer_text(choices.get(given, given))}')
            right_lines.append(f'{title}：{_answer_text(choices.get(expected, expected))}')
        wrong = '\n'.join(wrong_lines)
        right = '代码核对：\n' + '\n'.join(right_lines)
        tag, reason = '无提示复测未通过', '复测时再核对题目改动的条件。'
    title = reference['title'] if reference else '待复盘的推导'
    if failed_retest and not issue:
        title += ' · 变式复测'
    return {'source_type': 'diagnosis', 'source_key': record['run_id'], 'title': title,
            'chapter_id': chapter, 'knowledge_id': knowledge, 'error_tag': tag,
            'problem': problem or '本次只提交了推导，请补充原题。', 'wrong_attempt': wrong,
            'right_method': right, 'reminder': reason, 'references_json': _json(references),
            'retest_case': case, 'retest_params_json': _json(verification['parameters']) if case and verification else None,
            'confidence': record['confidence'] if failed_retest else None, 'was_wrong': 1}


def _sync(store, index, chapters):
    now = store._timestamp()
    with store._connection() as connection:
        connection.execute('BEGIN IMMEDIATE')
        rows = connection.execute('''
            SELECT d.run_id, d.payload, a.correct, a.confidence, a.answer, a.step_results,
                (SELECT json_extract(m.content, '$.problem') FROM messages AS m
                 WHERE m.session_id = d.session_id AND m.role = 'user'
                    AND json_extract(m.content, '$.run_id') = d.run_id ORDER BY m.id DESC LIMIT 1) AS problem
            FROM diagnoses AS d
            LEFT JOIN attempts AS a ON a.session_id = d.session_id AND a.run_id = d.run_id
            WHERE NOT EXISTS (SELECT 1 FROM mistakes WHERE source_type = 'diagnosis' AND source_key = d.run_id)
            ORDER BY d.rowid
        ''').fetchall()
        added = 0
        for row in rows:
            if fields := _diagnosis_fields(row, index, chapters):
                added += _insert(connection, now, fields, auto=True) is not None
        connection.execute('''
            UPDATE mistakes SET confidence = a.confidence, updated_at = ?
            FROM attempts AS a JOIN diagnoses AS d ON d.session_id = a.session_id AND d.run_id = a.run_id
            WHERE mistakes.source_type = 'diagnosis' AND mistakes.source_key = d.run_id AND mistakes.deleted = 0
                AND mistakes.confidence IS NULL AND a.correct = 0 AND a.confidence IS NOT NULL
        ''', (now,))
        return {'added': added, 'total': _total(connection)}


def _handwritten_transcription(connection, selection):
    if selection.source_type != 'exam' or not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'exam_handwritten_submissions'").fetchone():
        return ''
    row = connection.execute('SELECT graded_questions FROM exam_handwritten_submissions WHERE exam_id = ?',
                             (selection.assessment_id,)).fetchone()
    if row and row['graded_questions']:
        return next((question['transcription'] for question in json.loads(row['graded_questions'])
                     if question['question_id'] == selection.question_id), '')
    return ''


def _assessment_fields(selection, connection, chapters, index):
    table = 'practice_exams' if selection.source_type == 'exam' else 'practice_quizzes'
    assessment = connection.execute(f'SELECT * FROM {table} WHERE id = ?', (selection.assessment_id,)).fetchone()
    if assessment is None:
        raise HTTPException(404, '找不到这份作答。')
    if assessment['status'] == 'active':
        raise HTTPException(409, '请在交卷批改后加入错题本。')
    question = next((row for row in json.loads(assessment['questions']) if row['id'] == selection.question_id), None)
    result = next((row for row in json.loads(assessment['results']) if row['question_id'] == selection.question_id), None)
    if question is None or result is None:
        raise HTTPException(404, '找不到这道题的批改结果。')
    steps = result['steps']
    ids = [step['reference']['id'] for step in steps if (step.get('reference') or {}).get('verified') is True]
    knowledge = question.get('knowledge_id')
    references = _reference_rows(ids, index)
    first = next((step for step in steps if step['earned'] < step['points']), None)
    attempt = connection.execute('SELECT correct, wrong_causes FROM attempts WHERE session_id = ? AND run_id = ?',
                                 (selection.assessment_id, selection.question_id)).fetchone()
    causes = json.loads(attempt['wrong_causes']) if attempt else []
    cause = next(iter(causes), (first or {}).get('cause'))
    tag = ERROR_LABELS.get(cause, '采分点失分') if first else '标记复习'
    wrong = '\n'.join(f"{step['prompt']}：{_answer_text(step.get('answer'))}" for step in steps)
    if transcription := _handwritten_transcription(connection, selection):
        wrong = f'手写作答\n{transcription}\n核对后的分步答案\n{wrong}'
    method = '\n'.join(f"{step['prompt']} · 参考：{_answer_text(step.get('expected'))}。"
                       + re.sub(r'^(?:得分|此步不符|此步未作答|此步答案格式无法评分)。', '', step['reason']) for step in steps)
    chapter = question.get('chapter_id') or _chapter(index.get(knowledge), chapters)
    review = question.get('review') or {}
    case = review.get('case')
    if case not in CASES:
        case = next((key for key, spec in CASES.items() if spec['knowledge_id'] == knowledge), None)
    params = None
    if case and review.get('case') == case:
        params = {key: value for key, value in (review.get('params') or {}).items() if key in CASE_PARAMETERS[case]}
    return {'source_type': selection.source_type, 'source_key': f'{selection.assessment_id}:{selection.question_id}',
            'title': question['title'], 'chapter_id': chapter, 'knowledge_id': knowledge, 'problem': question['stem'],
            'wrong_attempt': wrong, 'right_method': method, 'reminder': first['reason'] if first else '',
            'references_json': _json(references), 'retest_case': case, 'retest_params_json': _json(params) if case and params else None,
            'error_tag': tag, 'confidence': result.get('confidence'), 'was_wrong': bool(attempt and attempt['correct'] == 0)}


def _handbook(data, filters, chapters, date):
    from backend.pdf_export import html_document, math_text

    title = '哈工大（深圳）概率论与数理统计 · 个人错题复盘手册'
    scope = [chapters.get(filters.chapter_id, '全部章节'), {'all': '全部', 'mastered': '已掌握', 'unmastered': '未掌握'}[filters.status]]
    if filters.due_only:
        scope.append('到期复盘')
    if filters.overconfident:
        scope.append('曾很有把握却做错')
    if filters.source_type:
        scope.append(SOURCE_LABELS[filters.source_type])
    if filters.q:
        scope.append(f'搜索「{filters.q}」')
    summary = ''.join(f"<tr><td>{escape(row['title'])}</td><td>{row['count']}</td>"
                      f"<td>{row['unmastered']}</td><td>{row['due']}</td></tr>" for row in data['chapters'])
    body = [f'<h1>{title}</h1><p>导出日期 {date} · 错题 {data["count"]} 道</p>',
            f'<p>筛选范围 · {escape(" · ".join(scope))}</p>']
    if not summary:
        body.append('<p>当前筛选没有错题。</p>')
    else:
        body.append('<table><thead><tr><th>教材章节</th><th>错题数</th><th>未掌握</th><th>到期</th></tr></thead>'
                    f'<tbody>{summary}</tbody></table>')
    grouped = defaultdict(list)
    for item in data['items']:
        grouped[item['chapter_id']].append(item)
    number = 0
    for row in data['chapters']:
        body.append(f"<h2>{escape(row['title'])}</h2>")
        for item in grouped[row['id']]:
            number += 1
            label = SOURCE_LABELS[item['source_type']]
            tag = ' · ' + item['error_tag'] if item['error_tag'] else ''
            sections = [('problem', '原题', 'problem'), ('wrong_attempt', '我的作答', 'wrong'),
                        ('right_method', '个人笔记中的做法' if item['source_type'] == 'manual' else '正确关键思路与参考答案', 'right'),
                        ('reminder', '易错提醒', 'reminder')]
            body.append(f"<article class='avoid-break mistake-paper-card'><h3>{number}. {math_text(item['title'])}</h3>"
                        f"<p class='meta'>{escape(label + tag)}</p>")
            for key, heading, style in sections:
                if item[key]:
                    body.append(f"<section class='mistake-paper-block paper-{style}'><h4>{heading}</h4>")
                    parts = re.split(r'(^[ \t]*(?:代码核对\s*[：:]|精确概率)[^\r\n]*)', item[key], flags=re.M) if style == 'right' else [item[key]]
                    for index, part in enumerate(parts):
                        if part.strip():
                            highlight = ' paper-conclusion' if index % 2 else ''
                            body.append(f"<div class='math-text{highlight}'>{math_text(part.strip())}</div>")
                    body.append('</section>')
            if item['references']:
                links = '、'.join(f"{escape(ref['title'])} P.{ref['printed_page']}" for ref in item['references'])
                body.append(f'<p>HIT 教材印刷页 · {links}</p>')
            body.append('</article>')
    return html_document(title, ''.join(body), css='''
        .mistake-paper-card { border: 0.5pt solid #bfc8d4; padding: 3mm 4mm; margin: 3mm 0; }
        .mistake-paper-block { margin: 2mm 0; padding: 1.1mm 2mm; border-inline-start: 2.25pt solid #aeb5bd;
                               background: #f8f9fa; print-color-adjust: exact; }
        .paper-wrong { border-inline-start-color: #aa3957; background: #fbf0f3; }
        .paper-right { border-inline-start-color: #28724d; background: #f1f7f1; }
        .paper-reminder { border-inline-start-color: #9e681d; background: #fff8e9; }
        .mistake-paper-block h4 { margin: 0 0 0.5mm; font-size: 10pt; }
        .paper-conclusion { font-weight: 700; background: #e9f3e9; margin-block: 0.6mm; padding-inline: 1mm; }
    ''')


def build_mistakes_router(store: Store, chapters: dict[str, str], *, config: llm.LLMConfig | None = None):
    router = APIRouter(prefix='/api/mistakes', tags=['错题本'])
    with store._connection() as connection:
        connection.execute(SCHEMA)

    def due_knowledge():
        now = store.clock()
        return {row['knowledge_id'] for row in store.get_review_queue() if datetime.fromisoformat(row['due_at']) <= now}

    def validate_fields(fields, index):
        if fields.get('chapter_id') is not None and fields['chapter_id'] not in chapters:
            raise HTTPException(422, '请选择教材第 1–9 章或留空。')
        if 'reference_ids' in fields:
            ids = fields.pop('reference_ids')
            if any(key not in index for key in ids):
                raise HTTPException(422, '只能引用已核对的教材条目。')
            fields['references_json'] = _json(_reference_rows(ids, index))
        return fields

    def notebook(filters):
        if filters.chapter_id is not None and filters.chapter_id not in chapters:
            raise HTTPException(422, '请选择教材第 1–9 章或留空。')
        index = _verified_index()
        _sync(store, index, chapters)
        due = due_knowledge()
        search = filters.q.strip().casefold()
        with store._connection() as connection:
            rows = connection.execute('SELECT * FROM mistakes WHERE deleted = 0 ORDER BY created_at DESC, id DESC').fetchall()
        matches = []
        counts = defaultdict(lambda: {'count': 0, 'unmastered': 0, 'due': 0})
        for row in rows:
            if filters.chapter_id and row['chapter_id'] != filters.chapter_id:
                continue
            if filters.source_type and row['source_type'] != filters.source_type:
                continue
            if filters.status != 'all' and bool(row['mastered']) != (filters.status == 'mastered'):
                continue
            item = _public(row, due, index)
            if (filters.due_only and not item['due_review']) or (filters.overconfident and not item['high_confidence_wrong']):
                continue
            if search and not any(search in item[field].casefold() for field in
                                  ('title', 'problem', 'wrong_attempt', 'right_method', 'reminder', 'error_tag')):
                continue
            matches.append(item)
            chapter = counts[item['chapter_id']]
            chapter['count'] += 1
            chapter['unmastered'] += not item['mastered']
            chapter['due'] += item['due_review']
        summary = [{'id': key, 'title': chapters.get(key, '未归章'), **counts[key]}
                   for key in sorted(counts, key=lambda key: key or '~')]
        return {'items': matches, 'total': len(rows), 'count': len(matches), 'chapters': summary}

    @router.get('')
    def list_mistakes(filters: Annotated[NotebookFilters, Query()]):
        return notebook(filters)

    @router.post('', status_code=201)
    def create_mistake(data: MistakeInput):
        index = _verified_index()
        fields = validate_fields(data.model_dump(exclude={'auto_classify'}), index)
        chapter_auto = False
        if data.auto_classify and fields['chapter_id'] is None:
            fields['chapter_id'], _ = classify_entry(fields, chapters, config)
            chapter_auto = fields['chapter_id'] is not None
        with store._connection() as connection:
            row = _insert(connection, store._timestamp(), fields | {'source_type': 'manual', 'source_key': uuid4().hex})
        return _public(row, due_knowledge(), index) | ({'chapter_auto': chapter_auto}
                                                       if 'auto_classify' in data.model_fields_set else {})

    @router.patch('/{mistake_id}')
    def update_mistake(mistake_id: MistakeId, data: MistakePatch):
        index = _verified_index()
        fields = validate_fields(data.model_dump(exclude_unset=True, exclude={'auto_classify'}), index)
        chapter_auto = False
        inferred_without_override = False
        if data.auto_classify and fields.get('chapter_id') is None:
            with store._connection() as connection:
                current = connection.execute('SELECT * FROM mistakes WHERE id = ? AND deleted = 0', (mistake_id,)).fetchone()
            if current is not None:
                effective = dict(current) | fields
                if effective['chapter_id'] is None:
                    chapter, _ = classify_entry(effective, chapters, config)
                    if chapter is not None:
                        inferred_without_override = 'chapter_id' not in fields
                        fields['chapter_id'] = chapter
                        chapter_auto = True
        with store._connection() as connection:
            if fields:
                fields['updated_at'] = store._timestamp()
                assignments = ', '.join('chapter_id = COALESCE(chapter_id, :chapter_id)'
                                        if field == 'chapter_id' and inferred_without_override else f'{field} = :{field}'
                                        for field in fields)
                row = connection.execute(f'UPDATE mistakes SET {assignments} WHERE id = :id AND deleted = 0 RETURNING *',
                                         fields | {'id': mistake_id}).fetchone()
            else:
                row = connection.execute('SELECT * FROM mistakes WHERE id = ? AND deleted = 0', (mistake_id,)).fetchone()
        if row is None:
            raise HTTPException(404, '这道错题已不存在。')
        return _public(row, due_knowledge(), index) | ({'chapter_auto': chapter_auto and row['chapter_id'] == fields.get('chapter_id')}
                                                       if 'auto_classify' in data.model_fields_set else {})

    @router.delete('/{mistake_id}', status_code=204)
    def delete_mistake(mistake_id: MistakeId):
        with store._connection() as connection:
            connection.execute('UPDATE mistakes SET deleted = 1, updated_at = ? WHERE id = ? AND deleted = 0',
                               (store._timestamp(), mistake_id))

    @router.post('/sync-diagnoses')
    def sync_diagnoses():
        return _sync(store, _verified_index(), chapters)

    @router.post('/from-assessment')
    def from_assessment(data: AssessmentSelection):
        index = _verified_index()
        now = store._timestamp()
        with store._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            fields = _assessment_fields(data, connection, chapters, index)
            row = connection.execute('SELECT * FROM mistakes WHERE source_type = ? AND source_key = ?',
                                     (fields['source_type'], fields['source_key'])).fetchone()
            included = data.included if data.included is not None else row is None or bool(row['deleted'])
            if included and row is None:
                row = _insert(connection, now, fields)
            elif included and row['deleted']:
                # Restore personal notes. Refresh the saved solution and the grading snapshot.
                restored = {key: fields[key] for key in ('wrong_attempt', 'right_method', 'error_tag', 'confidence', 'was_wrong')}
                row = connection.execute('''UPDATE mistakes SET deleted = 0, updated_at = :now,
                    wrong_attempt = :wrong_attempt, right_method = :right_method, error_tag = :error_tag,
                    confidence = :confidence, was_wrong = :was_wrong WHERE id = :id RETURNING *''',
                    restored | {'now': now, 'id': row['id']}).fetchone()
            elif not included and row is not None and not row['deleted']:
                connection.execute('UPDATE mistakes SET deleted = 1, updated_at = ? WHERE id = ?', (now, row['id']))
            total = _total(connection)
        return {'included': included, 'item': _public(row, due_knowledge(), index) if included else None, 'total': total}

    @router.get('/export/pdf')
    def export_mistakes(filters: Annotated[NotebookFilters, Depends()], format: Literal['pdf', 'html'] = 'pdf'):
        from backend.pdf_export import export_document

        html = _handbook(notebook(filters), filters, chapters, store.clock().date().isoformat())
        return export_document(html, 'HIT 概率论与数理统计 · 个人复盘手册', 'hit-probability-mistakes.pdf', format=format)

    return router
