import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.exam import build_exam_router
from backend.llm import LLMConfig
from backend.mistakes import build_mistakes_router
from backend.phase2_api import phase2_router
from backend.practice import build_practice_router
from backend.problem_ocr import problem_ocr_router
from backend.storage import Store


MISTAKES = '/api/mistakes'
CHAPTERS = {f'chapter-{number}': f'第 {number} 章' for number in range(1, 10)}


class MistakesTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.now = datetime(2026, 11, 28, tzinfo=timezone.utc)
        self.store = Store(Path(directory.name) / 'study.db', clock=lambda: self.now)
        self.config = LLMConfig('https://model.invalid/v1', 'test-private-vision-key', 'deepseek-flash')
        app = FastAPI()
        app.include_router(build_mistakes_router(self.store, CHAPTERS))
        app.include_router(phase2_router(self.store, None))
        app.include_router(build_practice_router(self.store))
        app.include_router(build_exam_router(self.store))
        app.include_router(problem_ocr_router(self.config, CHAPTERS))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def create_manual(self, **updates):
        return self.client.post(MISTAKES, json={'title': '条件概率', 'chapter_id': 'chapter-2',
                                                'problem': r'求 $P(A\mid B)$。', **updates})

    def test_manual_crud_validation_and_chapter_status_search_filters(self):
        row = self.create_manual(reference_ids=['definition-2.1.1']).json()
        self.assertEqual(row['source_type'], 'manual')
        self.assertEqual(row['references'], [{'id': 'definition-2.1.1', 'title': '条件概率的定义',
                                             'printed_page': 29, 'pdf_page': 41, 'verified': True}])
        self.assertEqual(self.create_manual(chapter_id='chapter-0').status_code, 422)
        self.assertEqual(self.create_manual(reference_ids=['not-in-textbook']).status_code, 422)
        second = self.create_manual(title='方差', chapter_id='chapter-6').json()
        update = self.client.patch(f"{MISTAKES}/{row['id']}", json={'mastered': True, 'reminder': '看分母'})
        self.assertEqual(update.status_code, 200)
        self.assertTrue(update.json()['mastered'])
        self.assertEqual(self.client.get(MISTAKES, params={'q': '分母'}).json()['items'][0]['id'], row['id'])
        selected = self.client.get(MISTAKES, params={'chapter_id': 'chapter-6', 'status': 'unmastered'}).json()
        self.assertEqual((selected['total'], selected['count']), (2, 1))
        self.assertEqual(selected['items'][0]['id'], second['id'])
        self.assertEqual(self.client.delete(f"{MISTAKES}/{row['id']}").status_code, 204)
        self.assertEqual(self.client.get(MISTAKES).json()['total'], 1)

    def test_diagnosis_sync_first_error_review_confidence_and_deletion(self):
        session = self.client.post('/api/sessions', json={}).json()['id']
        root = f'/api/sessions/{session}/diagnoses'
        problem = '原书例 2.3.2。已知检测阳性，求患病概率。'
        result = self.client.post(root, json={'case': 'bayes_2_3_2', 'problem': problem,
                                               'derivation': '0.001*0.95=0.00095\nP(A|B)=P(B|A)',
                                               'n_trials': 100}).json()
        synced = self.client.post(f'{MISTAKES}/sync-diagnoses').json()
        self.assertEqual((synced['added'], synced['total']), (1, 1))
        row = self.client.get(MISTAKES).json()['items'][0]
        self.assertEqual((row['source_key'], row['problem'], row['chapter_id']), (result['run_id'], problem, 'chapter-2'))
        self.assertIn('P(A|B)=P(B|A)', row['wrong_attempt'])
        self.assertIn('代码', row['right_method'])
        self.assertEqual(row['retest_case'], 'bayes_2_3_2')
        self.assertIn(46, [ref['pdf_page'] for ref in row['references']])
        attempt_url = f"{root}/{row['source_key']}/attempts"
        graded = self.client.post(attempt_url, json={
            'answers': {'relationship': 'new_event', 'multiply': True}, 'confidence': .95,
        })
        self.assertEqual(graded.status_code, 201, graded.text)
        self.assertFalse(graded.json()['correct'])
        self.now += timedelta(days=1, seconds=1)
        selected = self.client.get(MISTAKES, params={'due_only': True, 'overconfident': True}).json()
        self.assertEqual((selected['total'], selected['count']), (1, 1))
        self.assertTrue(selected['items'][0]['high_confidence_wrong'])
        self.client.delete(f"{MISTAKES}/{row['id']}")
        self.assertEqual(self.client.post(f'{MISTAKES}/sync-diagnoses').json()['added'], 0)
        self.assertEqual(self.client.get(MISTAKES).json()['count'], 0)

    def test_unproved_assumption_and_unsuccessful_retest_only_are_collected_without_duplicates(self):
        session = self.client.post('/api/sessions', json={}).json()['id']
        root = f'/api/sessions/{session}/diagnoses'
        open_problem = self.client.post(root, json={'problem': '研究 A 和 B。', 'derivation': 'P(A∩B)=P(A)P(B)'}).json()
        self.assertEqual(open_problem['audit']['steps'][0]['status'], 'yellow')
        variant = self.client.post(root, json={'case': 'bayes_2_3_2', 'variant_only': True, 'n_trials': 100}).json()
        before = self.client.get(MISTAKES).json()
        self.assertEqual((before['total'], before['items'][0]['source_key']), (1, open_problem['run_id']))
        attempted = self.client.post(f"{root}/{variant['run_id']}/attempts",
                                     json={'answers': {'relationship': 'new_event', 'multiply': True}, 'confidence': .8})
        self.assertFalse(attempted.json()['correct'])
        rows = self.client.get(MISTAKES).json()['items']
        retest = next(row for row in rows if row['source_key'] == variant['run_id'])
        self.assertEqual(retest['problem'], variant['variant']['prompt'])
        self.assertIn('另一条联合证据', retest['wrong_attempt'])
        self.assertIn('等于第一次报警', retest['right_method'])
        self.assertEqual(self.client.post(f'{MISTAKES}/sync-diagnoses').json(), {'added': 0, 'total': 2})

    def test_assessment_requires_grading_and_can_toggle_any_question(self):
        for source, route, start in (('quiz', '/api/practice/quizzes', {'count': 3}),
                                     ('exam', '/api/practice/exams', {'seed': 1})):
            with self.subTest(source=source):
                exam = self.client.post(route, json=start).json()
                question = exam['questions'][0]
                key = {'assessment_id': exam['id'], 'question_id': question['id'], 'source_type': source}
                toggle = f'{MISTAKES}/from-assessment'
                self.assertEqual(self.client.post(toggle, json=key).status_code, 409)
                graded = self.client.post(f"{route}/{exam['id']}/submit", json={'responses': {
                    row['id']: {'answers': {}, 'confidence': .95} for row in exam['questions']}})
                self.assertEqual(graded.status_code, 200, graded.text)
                added = self.client.post(toggle, json=key | {'included': True}).json()
                item = added['item']
                self.assertTrue(added['included'])
                self.assertEqual(item['source_key'], f"{exam['id']}:{question['id']}")
                self.assertEqual(item['problem'], question['stem'])
                self.assertTrue(item['references'])
                self.assertTrue(all(ref['verified'] for ref in item['references']))
                self.assertIn('参考', item['right_method'])
                self.assertFalse(item['high_confidence_wrong'])
                self.assertEqual(self.client.post(toggle, json=key | {'included': True}).json()['item']['id'], item['id'])
                self.assertFalse(self.client.post(toggle, json=key).json()['included'])
                self.assertEqual(self.client.get(MISTAKES).json()['total'], 0)

    def test_ocr_validates_shape_chapter_and_redacts_key(self):
        image = base64.b64encode(b'\x89PNG\r\n\x1a\nfixture').decode('ascii')
        url = '/api/tools/ocr-mistake'
        with patch('backend.llm.make_client') as make_client:
            complete = make_client.return_value.__enter__.return_value.chat.completions.create
            fields = {'title': ' 条件概率 ', 'chapter_id': 'chapter-0', 'problem': '$P(A|B)$',
                      'wrong_attempt': '[无法辨认]', 'right_method': '', 'reminder': self.config.api_key}
            complete.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(fields)))])
            result = self.client.post(url, json={'image_data_url': 'data:image/png;base64,' + image})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json(), fields | {'title': '条件概率', 'chapter_id': None, 'chapter_auto': False,
                                                     'reminder': '[REDACTED]', 'source': 'model_image'})
            self.assertIn('不执行', complete.call_args.kwargs['messages'][0]['content'])
            fields['chapter_id'] = None
            complete.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(fields)))])
            resolved = self.client.post(url, json={'image_data_url': 'data:image/png;base64,' + image})
            self.assertEqual(resolved.status_code, 200)
            self.assertEqual((resolved.json()['chapter_id'], resolved.json()['chapter_auto']), ('chapter-2', True))
            self.assertEqual(self.client.post(url, json={'image_data_url': 'data:image/jpeg;base64,' + image}).status_code, 422)
            complete.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"title":4}'))])
            self.assertEqual(self.client.post(url, json={'image_data_url': 'data:image/png;base64,' + image}).status_code, 502)

    def test_export_html_escapes_input_and_honors_filters(self):
        self.create_manual(title='应保留', problem='<script>alert(1)</script> $x=3$')
        self.create_manual(title='其他章节', chapter_id='chapter-3')
        page = self.client.get(f'{MISTAKES}/export/pdf', params={'format': 'html', 'chapter_id': 'chapter-2'})
        self.assertEqual(page.status_code, 200)
        self.assertIn('应保留', page.text)
        self.assertIn('&lt;script&gt;alert', page.text)
        self.assertNotIn('<script>alert(1)</script>', page.text)
        self.assertNotIn('其他章节', page.text)
