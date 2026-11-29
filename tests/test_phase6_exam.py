from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sympy import Rational

from backend.exam import build_exam_router, generate_exam
from backend.practice import build_practice_router
from backend.storage import Store


class ExamGenerationTests(unittest.TestCase):
    def test_blueprint_seed_and_verification(self):
        exam = generate_exam(19)
        self.assertEqual(exam, generate_exam(19))
        self.assertNotEqual([q['stem'] for q in exam], [q['stem'] for q in generate_exam(20)])
        self.assertEqual(Counter(q['kind'] for q in exam), {'fill': 5, 'choice': 5, 'written': 7})
        self.assertEqual([q['max_points'] for q in exam if q['kind'] == 'written'], [5, 5, 8, 8, 10, 10, 4])
        self.assertEqual(sum(q['max_points'] for q in exam), 70)
        weights = Counter()
        for q in exam:
            weights[q['chapter_id']] += q['max_points']
            self.assertEqual(sum(s['points'] for s in q['steps']), q['max_points'])
            for s in q['steps']:
                if 'choices' in s:
                    self.assertEqual(len({o['label'] for o in s['choices']}), len(s['choices']))
                    self.assertIn(s['expected'], [o['value'] for o in s['choices']])
            for v in q['verification']:
                self.assertGreater(v['n_eff'], 0)
                self.assertLessEqual(v['n_eff'], v['N'])
                self.assertLessEqual(v['wilson_width'], .04)
                lo, hi = v['wilson_95']
                self.assertLessEqual(lo, v['analytic_probability'])
                self.assertGreaterEqual(hi, v['analytic_probability'])
        self.assertEqual(set(weights), {f'chapter-{n}' for n in range(1, 8)})
        self.assertEqual([key for key, _ in weights.most_common(3)], ['chapter-7', 'chapter-4', 'chapter-5'])

    def test_structural_conditions_change_and_ci_endpoints(self):
        papers = [generate_exam(seed) for seed in range(8)]
        self.assertGreater(len({next(q for q in paper if q['template_id'] == 'screening')['stem'] for paper in papers}), 1)
        ci = [next(q for q in paper if q['template_id'] == 'confidence-interval') for paper in papers]
        self.assertEqual({q['steps'][0]['expected'] for q in ci}, {'z', 't'})
        for q in ci:
            steps = {s['id']: s['expected'] for s in q['steps']}
            self.assertIn('标准正态为', q['stem'])
            self.assertRegex(q['stem'], r't\(\d+\) 为 \d+\.\d+')
            self.assertEqual(Rational(steps['upper']) - Rational(steps['lower']), 2 * Rational(steps['margin']))
        clt = next(q for q in papers[0] if q['template_id'] == 'central-limit')
        self.assertEqual(set(re.findall(r'Φ\((-?\d+)\)', clt['stem'])), {'-1', '0', '1'})

    def test_screening_and_joint_density_against_independent_arithmetic(self):
        questions = {q['template_id']: q for q in generate_exam(19)}
        screening = questions['screening']
        prior, sensitivity, false_rate = map(Fraction, re.findall(r'\d+/\d+', screening['stem']))
        repeat = 1 if '原样显示' in screening['stem'] else 2
        true_alarms = prior * sensitivity**repeat
        false_alarms = (1 - prior) * false_rate**repeat
        steps = {s['id']: Fraction(s['expected']) for s in screening['steps']}
        self.assertEqual(steps['total'], true_alarms + false_alarms)
        self.assertEqual(steps['posterior'], true_alarms / (true_alarms + false_alarms))
        self.assertEqual(screening['knowledge_id'], 'definition-2.4.1' if repeat == 1 else 'definition-2.1.1')
        joint = questions['joint-density']
        width = int(re.search(r'≤(\d+) 内', joint['stem'])[1])
        steps = {s['id']: Fraction(s['expected']) for s in joint['steps']}
        self.assertEqual(steps['density'], Fraction(2, width**2))
        self.assertEqual(steps['joint-event'], Fraction(1, 4))
        self.assertEqual(steps['marginal-event'], Fraction(3 if '0≤x≤y' in joint['stem'] else 1, 4))


class ExamWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now = datetime(2026, 11, 28, tzinfo=timezone.utc)
        self.store = Store(Path(self.temp.name) / 'test.db', clock=lambda: self.now)
        app = FastAPI()
        app.include_router(build_practice_router(self.store))
        app.include_router(build_exam_router(self.store))
        self.client = TestClient(app)
        self.url = '/api/practice/exams'

    def test_resume_redact_submit_export_and_record_once(self):
        started = self.client.post(self.url, json={'seed': 19})
        self.assertEqual(started.status_code, 201)
        exam = started.json()
        url = f'{self.url}/{exam["id"]}'
        self.assertEqual(exam['duration_minutes'], 120)
        self.assertEqual(exam['max_points'], 70)
        self.assertIsNone(exam['results'])
        self.assertNotIn('seed', exam)
        self.assertNotIn('expected', exam['questions'][0]['steps'][0])
        self.assertNotIn('verification', exam['questions'][0])
        self.assertNotIn('seed', self.client.get(self.url).json()['exams'][0])
        self.assertEqual(self.client.get(f'{url}/export').status_code, 409)
        self.assertEqual(self.client.post(self.url, json={'seed': 20}).json()['id'], exam['id'])
        q = generate_exam(19)[0]
        first = {q['id']: {'answers': {q['steps'][0]['id']: q['steps'][0]['expected']}}}
        self.assertEqual(self.client.patch(url, json={'responses': first}).status_code, 200)
        self.assertEqual(self.client.post(f'{url}/submit').status_code, 422)
        more = {q['id']: {'confidence': .95}}
        self.assertEqual(self.client.patch(url, json={'responses': more}).status_code, 200)
        saved = self.client.get(url).json()['responses'][q['id']]
        self.assertEqual(saved['answers'], first[q['id']]['answers'])
        result = self.client.post(f'{url}/submit').json()
        self.assertEqual((result['status'], result['points'], result['seed']), ('submitted', 2, 19))
        self.assertEqual(sum(row['lost'] for row in result['results']['chapter_losses']), 68)
        self.assertEqual(sum(row['lost'] for row in result['results']['cause_losses']), 68)
        self.assertTrue(result['results']['questions'][0]['steps'][0]['reference']['verified'])
        self.assertEqual(self.client.post(f'{url}/submit').json(), result)
        self.assertEqual(self.store.get_mastery(q['knowledge_id'])['count'], 1)
        self.assertEqual(self.store.get_calibration()['count'], 1)
        self.assertEqual(len(self.store.get_review_queue()), 1)
        export = self.client.get(f'{url}/export')
        self.assertIn('text/markdown', export.headers['content-type'])
        self.assertIn('按往年深圳卷题型与分值结构生成，非押题预测', export.text)
        self.assertIn('2 / 70', export.text)

    def test_only_one_timed_assessment_can_be_active(self):
        quizzes = '/api/practice/quizzes'
        self.assertEqual(self.client.post(quizzes).status_code, 201)
        self.assertEqual(self.client.post(self.url, json={'seed': 19}).status_code, 409)
        self.now += timedelta(minutes=15)
        self.assertEqual(self.client.post(self.url, json={'seed': 19}).status_code, 201)
        self.assertEqual(self.client.post(quizzes).status_code, 409)
        self.assertEqual(self.client.get(quizzes).json()['quizzes'][0]['status'], 'expired')

    def test_expiration_grades_only_saved_answers(self):
        exam = self.client.post(self.url, json={'seed': 20}).json()
        url = f'{self.url}/{exam["id"]}'
        q = generate_exam(20)[0]
        step = q['steps'][0]
        self.assertEqual(self.client.patch(url, json={'responses': {'bad-id': {}}}).status_code, 422)
        self.assertEqual(self.client.patch(url, json={'responses': {q['id']: {'answers': {step['id']: '99999'}}}}).status_code, 200)
        self.now += timedelta(minutes=120)
        expired = self.client.post(f'{url}/submit', json={'responses': {q['id']: {'answers': {step['id']: step['expected']}}}}).json()
        self.assertEqual((expired['status'], expired['responses'][q['id']]['answers'][step['id']]), ('expired', '99999'))
        self.assertEqual(len(self.store.get_review_queue()), 1)
        self.assertEqual(self.store.get_review_queue()[0]['wrong_causes'], [])
        self.assertEqual(self.client.get(self.url).json()['exams'][0]['status'], 'expired')

    def test_concurrent_start_and_submit_commit_once(self):
        quizzes = '/api/practice/quizzes'
        with ThreadPoolExecutor() as pool:
            statuses = sorted(pool.map(lambda url: self.client.post(url, json={'seed': 19} if url == self.url else None).status_code,
                                        (self.url, quizzes)))
        self.assertEqual(statuses, [201, 409])
        # Advance past either possible winner and start a fresh paper for the submission race.
        self.now += timedelta(minutes=120)
        exam = self.client.post(self.url, json={'seed': 19}).json()
        url = f'{self.url}/{exam["id"]}/submit'
        q = next(q for q in generate_exam(19) if q['template_id'] == 'screening')
        likelihood = q['steps'][0]['expected']
        body = {'responses': {q['id']: {'confidence': .95, 'answers': {'likelihood': likelihood, 'posterior': likelihood}}}}
        with ThreadPoolExecutor() as pool:
            results = list(pool.map(lambda _: self.client.post(url, json=body).json(), range(2)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0]['points'], 1)
        self.assertEqual(self.store.get_mastery(q['knowledge_id'])['count'], 1)
        self.assertEqual(self.store.get_calibration()['high_confidence_wrong_count'], 1)
        self.assertIn('conditional_direction', self.store.get_review_queue()[0]['wrong_causes'])


if __name__ == '__main__':
    unittest.main()
