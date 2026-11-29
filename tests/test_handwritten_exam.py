import base64
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient
import pymupdf

from backend.exam import build_exam_router, generate_exam
from backend.exam_pdf import build_exam_pdf_router
from backend.handwritten_exam import build_handwritten_exam_router
from backend.llm import LLMConfig
from backend.mistakes import build_mistakes_router
from backend.storage import Store
from backend.tools.textbook import get_item


def data_url(mime, contents):
    return f'data:{mime};base64,' + base64.b64encode(contents).decode('ascii')


class HandwrittenExamTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.now = datetime(2026, 11, 28, tzinfo=timezone.utc)
        self.store = Store(Path(tmp.name) / 'test.db', clock=lambda: self.now)
        self.config = LLMConfig('https://vision.example.test/v1', 'local-test-secret', 'deepseek-flash')
        app = FastAPI()
        app.include_router(build_exam_router(self.store))
        app.include_router(build_handwritten_exam_router(self.store, self.config))
        app.include_router(build_exam_pdf_router(self.store))
        app.include_router(build_mistakes_router(self.store, {}))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.exam = self.client.post('/api/practice/exams', json={'seed': 19}).json()
        self.exam_path = f'/api/practice/exams/{self.exam["id"]}'
        self.path = self.exam_path + '/handwritten'
        self.questions = generate_exam(19)

    def enable(self):
        response = self.client.put(self.path + '/mode', json={'enabled': True})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def pdf(self, pages=2):
        with pymupdf.open() as document:
            for number in range(pages):
                page = document.new_page()
                page.insert_text((35, 80), f'Practice scan page {number + 1}')
            return {'name': 'answer.pdf', 'data_url': data_url('application/pdf', document.tobytes())}

    def test_multi_page_ocr_payload_and_warnings(self):
        before = self.client.get(self.path).json()
        self.assertEqual((before['enabled'], before['revision'], before['questions']), (False, 0, []))
        active = self.enable()
        book = self.pdf()
        q = self.questions[0]
        step = q['steps'][0]
        found = {'questions': [{'question_id': q['id'], 'transcription': f'$X=2$ {self.config.api_key}',
                                'answers': {step['id']: '2', 'unknown': 'x'}}]}
        response = lambda payload: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
        call = MagicMock(side_effect=[response(found), response({'questions': []})])
        with patch('backend.handwritten_exam.llm.make_client') as client:
            client.return_value.__enter__.return_value.chat.completions.create = call
            result = self.client.post(self.path + '/transcribe', json={'pages': [book]})
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(call.call_count, 2)
        self.assertEqual(body['revision'], active['revision'] + 1)
        self.assertEqual(len(body['questions']), 17)
        self.assertIn('第 2 页', body['warnings'][0])
        self.assertNotIn(self.config.api_key, result.text)
        row = body['questions'][0]
        self.assertEqual(row['answers'], {step['id']: '2'})
        self.assertEqual(row['confidence'], None)
        self.assertEqual(self.client.get(self.path).json(), body)
        for arguments in call.call_args_list:
            messages = arguments.kwargs['messages']
            text = messages[1]['content'][0]['text']
            image = messages[1]['content'][1]['image_url']['url']
            self.assertIn(q['id'], text)
            self.assertIn(step['prompt'], text)
            for internal_key in ('expected', 'verification_candidates', 'misconceptions', 'reference_id', self.config.api_key):
                self.assertNotIn(internal_key, text)
            self.assertTrue(image.startswith('data:image/png;base64,iVBORw'))

    def test_invalid_type_pages_and_secrets(self):
        self.enable()
        with patch('backend.handwritten_exam.llm.make_client') as client:
            for files in [[self.pdf(13)], [self.pdf(), self.pdf()],
                          [{'name': 'x.png', 'data_url': data_url('image/png', self.config.api_key.encode())}]]:
                response = self.client.post(self.path + '/transcribe', json={'pages': files})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertNotIn(self.config.api_key, response.text)
            client.return_value.__enter__.return_value.chat.completions.create.side_effect = RuntimeError(self.config.api_key)
            response = self.client.post(self.path + '/transcribe', json={'pages': [self.pdf(1)]})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn(self.config.api_key, response.text)

    def test_pdf_inspect_and_arrange_pages_before_ocr(self):
        self.enable()
        document = self.pdf(3)
        info = self.client.post(self.path + '/inspect', json={'pages': [document]})
        self.assertEqual(info.status_code, 200)
        self.assertEqual(info.json(), {'page_count': 3})
        args = lambda order: {'pages': [document], 'page_order': order}
        result = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"questions":[]}'))])
        with patch('backend.handwritten_exam.llm.make_client') as client:
            call = client.return_value.__enter__.return_value.chat.completions.create
            call.return_value = result
            for bad in [[1, 1], [4], [], [0]]:
                self.assertEqual(self.client.post(self.path + '/transcribe', json=args(bad)).status_code, 422)
            call.assert_not_called()
            response = self.client.post(self.path + '/transcribe', json=args([3, 1]))
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(call.call_count, 2)
            self.assertEqual([text.split(' 页')[0][-1] for text in response.json()['warnings']], ['3', '1'])

    def test_accepts_mixed_png_and_jpeg_photos_in_order(self):
        self.enable()
        with pymupdf.open() as document:
            pixmap = document.new_page().get_pixmap()
            files = [{'name': f'scan.{kind}', 'data_url': data_url('image/' + kind, pixmap.tobytes(kind))}
                     for kind in ('jpeg', 'png')]
        result = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"questions":[]}'))])
        with patch('backend.handwritten_exam.llm.make_client') as client:
            call = client.return_value.__enter__.return_value.chat.completions.create
            call.return_value = result
            response = self.client.post(self.path + '/transcribe', json={'pages': files})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(call.call_count, 2)
            images = [args.kwargs['messages'][1]['content'][1]['image_url']['url'] for args in call.call_args_list]
            self.assertEqual(images, [entry['data_url'] for entry in files])

    def test_grade_after_printed_deadline_and_replace_independent_attempt(self):
        version = self.enable()['revision']
        q = self.questions[0]
        step = q['steps'][0]
        mistake = '999'
        fake_pdf = Response(b'%PDF-test', media_type='application/pdf')
        with patch('backend.exam_pdf.export_document', return_value=fake_pdf) as output:
            self.assertEqual(self.client.get(self.exam_path + '/paper.pdf').status_code, 200)
            output.assert_called_once()
        self.assertEqual(self.client.post(self.exam_path + '/submit', json={'responses': {}}).status_code, 409)
        self.now += timedelta(hours=3)
        self.assertEqual(self.client.get(self.exam_path).json()['status'], 'active')
        self.assertEqual(self.client.get(self.exam_path + '/answer.pdf').status_code, 409)
        self.assertEqual(self.client.get(self.exam_path + '/export').status_code, 409)
        self.assertEqual(self.client.post('/api/practice/exams', json={'seed': 2}).json()['id'], self.exam['id'])
        question = {'question_id': q['id'], 'transcription': '$X=999$', 'confidence': 0.95,
                    'answers': {step['id']: mistake}}
        submit = lambda row, revision: self.client.post(self.path + '/grade', json={'questions': [row], 'revision': revision})
        first = submit(question, version)
        self.assertEqual(first.status_code, 200, first.text)
        result = first.json()
        self.assertEqual((result['status'], result['points']), ('submitted', 0))
        attempt = self.store.get_attempt(self.exam['id'], q['id'])
        self.assertTrue(attempt['high_confidence_wrong'])
        self.assertTrue(get_item(q['knowledge_id'])['verified'])

        other = self.store.create_session('single')['id']
        self.store.record_attempt(other, 'other-run', q['knowledge_id'], False, False, .6, [], [])
        correct = question | {'transcription': f'$X={step["expected"]}$', 'answers': {step['id']: str(step['expected'])}}
        revised = submit(correct, result['handwritten']['revision'])
        self.assertEqual(revised.status_code, 200, revised.text)
        self.assertEqual(revised.json()['points'], q['max_points'])
        self.assertEqual(revised.json()['submitted_at'], result['submitted_at'])
        current = self.store.get_attempt(self.exam['id'], q['id'])
        self.assertEqual(current['id'], attempt['id'])
        self.assertTrue(current['correct'])
        self.assertEqual(len(self.store.get_attempts()), 2)
        self.assertEqual(self.store.get_mastery(q['knowledge_id'])['count'], 2)
        self.assertEqual(self.store.get_mastery(q['knowledge_id'])['alpha'], 2)
        self.assertEqual(self.store.get_mastery(q['knowledge_id'])['beta'], 2)
        self.assertEqual(self.store.get_calibration()['high_confidence_wrong_count'], 0)
        self.assertEqual(self.client.get(self.exam_path).json()['points'], q['max_points'])
        self.assertEqual(self.client.get(self.path).json()['questions'][0]['transcription'], correct['transcription'])
        self.assertEqual(submit(question, result['handwritten']['revision']).status_code, 409)
        self.assertEqual(self.client.get(self.exam_path + '/export').status_code, 200)
        with patch('backend.exam_pdf.export_document', return_value=fake_pdf) as output:
            answer_pdf = self.client.get(self.exam_path + '/answer.pdf')
            self.assertEqual(answer_pdf.status_code, 200)
            output.assert_called_once()
        toggle = {'source_type': 'exam', 'assessment_id': self.exam['id'], 'question_id': q['id']}
        included = self.client.post('/api/mistakes/from-assessment', json=toggle | {'included': True})
        self.assertEqual(included.status_code, 200, included.text)
        self.assertIn(correct['transcription'], included.json()['item']['wrong_attempt'])
        self.assertTrue(included.json()['included'])
        self.assertFalse(self.client.post('/api/mistakes/from-assessment', json=toggle | {'included': False}).json()['included'])

    def test_switch_back_keeps_online_draft(self):
        q = self.questions[0]
        step = q['steps'][0]
        answer = {q['id']: {'answers': {step['id']: str(step['expected'])}, 'confidence': .80}}
        saved = self.client.patch(self.exam_path, json={'responses': answer})
        self.assertEqual(saved.status_code, 200)
        self.enable()
        switched = self.client.put(self.path + '/mode', json={'enabled': False})
        self.assertEqual(switched.status_code, 200, switched.text)
        self.assertEqual(self.client.get(self.exam_path).json()['responses'], answer)
        self.assertEqual(self.client.post(self.exam_path + '/submit', json={}).status_code, 200)
        self.assertEqual(self.client.put(self.path + '/mode', json={'enabled': True}).status_code, 409)
