import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

from backend.extended_audit import extract_facts
from backend.extended_diagnosis import _model_rows, enhance_diagnosis
from backend.llm import LLMConfig
from backend.main import create_app


PROBLEM = r"例1：$EX=2$，$EY=3$，$DX=4$，$DY=16$，$E[XY]=14$，求$P(|3X-2Y|\geq 3)\leq ?$"
DERIVATION = [
    r"解 $E(3X-2Y)=0$",
    r"$D(3X-2Y)=9D(X)+4D(Y)=100$",
    r"$P(|3X-2Y|-E(3X-2Y)|\geq 3)\leq \frac{D(3X-2Y)}{3^2}=\frac{100}{9}$",
]

EVENT_PROBLEM = '事件 A 和 B 互斥，而且各自都有正概率。判断 A 和 B 是否独立。'
EVENT_STEP = 'A 和 B 互斥，所以 A 和 B 独立。'
EVENT_EVIDENCE = '互斥使交集概率为零。题干给出两个边缘概率均为正，因此两者乘积为正。'


def event_review(line, text=EVENT_STEP, **changes):
    return {
        'line': line, 'status': 'red', 'reason': '互斥条件下不满足独立性的乘积公式。',
        'error_category': 'premise_violation', 'error_code': 'event_independence', 'textbook_query': '事件的独立性',
        'student_quote': text, 'evidence': EVENT_EVIDENCE,
    } | changes


def completion(*rows, tool_calls=(), reasoning=None):
    message = {'role': 'assistant', 'content': None if tool_calls else json.dumps({'steps': rows}, ensure_ascii=False)}
    if tool_calls:
        message['tool_calls'] = list(tool_calls)
    if reasoning is not None:
        message['reasoning_content'] = reasoning
    return ChatCompletion.model_validate({
        'id': 'chatcmpl-audit-test', 'object': 'chat.completion', 'created': 0, 'model': 'deepseek-flash',
        'choices': [{'index': 0, 'finish_reason': 'tool_calls' if tool_calls else 'stop', 'message': message}],
    })


def math_call(call_id, name, **arguments):
    return {
        'id': call_id, 'type': 'function',
        'function': {'name': name, 'arguments': json.dumps(arguments)},
    }


class ExtendedDiagnosisTests(unittest.TestCase):
    def test_open_ocr_text_has_exact_checks_and_is_persisted_for_notebook(self):
        with tempfile.TemporaryDirectory() as directory, TestClient(create_app(db_path=Path(directory) / 'test.db')) as client:
            session = client.post('/api/sessions', json={'mode': 'multi'}).json()['id']
            url = f'/api/sessions/{session}/diagnoses'
            response = client.post(url, json={'problem': PROBLEM, 'steps': DERIVATION})
            self.assertEqual(response.status_code, 201)
            result = response.json()
            self.assertIsNone(result['case'])
            self.assertIsNone(result['verification'])
            self.assertIsNone(result['variant'])
            self.assertEqual(result['audit']['first_error_line'], 2)
            first, second, third = result['audit']['steps']
            self.assertEqual(first['status'], 'green')
            self.assertEqual(second['status'], 'red')
            self.assertEqual(second['error_code'], 'variance_additivity')
            self.assertEqual(second['audit_source'], 'extended_symbolic')
            self.assertIn('8', second.get('code_conclusion', '') + second['reason'])
            self.assertIn('4', second['checked_value'])
            self.assertRegex((third.get('code_conclusion', '') + third['reason']).replace(' ', ''), r'4/9|\\frac\{4\}\{9\}')
            self.assertIn('第 2 行', result['first_question'])
            self.assertTrue(result['textbook']['matches'])
            self.assertTrue(all(row['verified'] is True for row in result['textbook']['matches']))
            restored = client.get(f"{url}/{result['run_id']}").json()
            self.assertEqual(restored['audit'], result['audit'])
            session_messages = client.get(f'/api/sessions/{session}').json()['messages']
            self.assertEqual(session_messages[-1]['content'], result)
            sync = client.post('/api/mistakes/sync-diagnoses')
            self.assertEqual(sync.status_code, 200)
            notebook = client.get('/api/mistakes?chapter_id=chapter-5').json()['items']
            self.assertEqual(len(notebook), 1)
            self.assertIn('第 2 行', notebook[0]['wrong_attempt'])
            self.assertIn('代码核对', notebook[0]['right_method'])

    def test_sealed_classifications_are_never_reaudited(self):
        original = [
            {'line': 1, 'status': 'green', 'reason': '既有等价', 'text': '1=1', 'error_code': None},
            {'line': 2, 'status': 'yellow', 'reason': '既有缺条件', 'text': '既有告警', 'error_code': 'event_independence'},
            {'line': 3, 'status': 'red', 'reason': '既有反例', 'text': '1=2', 'error_code': 'algebraic_mismatch'},
        ]
        run = MagicMock(config=None, model_calls=0, model_failures=[])
        payload = {'audit': {'steps': [dict(row) for row in original] + [{'line': 4, 'status': 'unverified', 'text': '3=4'}]},
                   'case': None, 'textbook': {}, 'first_question': ''}
        with patch('backend.extended_diagnosis.audit_step', return_value=None) as audit:
            enhance_diagnosis(run, payload, '', [])
        audit.assert_called_once_with('3=4', ANY)
        self.assertEqual(payload['audit']['steps'][:3], original)
        self.assertEqual(payload['audit']['first_error_line'], 3)

    def test_retest_only_bypasses_extension_and_preserves_spoiler_gate(self):
        with tempfile.TemporaryDirectory() as directory, TestClient(create_app(db_path=Path(directory) / 'test.db')) as client:
            session = client.post('/api/sessions', json={}).json()['id']
            url = f'/api/sessions/{session}/diagnoses'
            with patch('backend.extended_diagnosis.enhance_diagnosis') as extension:
                response = client.post(url, json={'case': 'sample_variance', 'variant_only': True, 'n_trials': 100})
            self.assertEqual(response.status_code, 201)
            extension.assert_not_called()
            diagnosis = response.json()
            self.assertTrue(diagnosis['retest_only'])
            self.assertNotIn('analytic_answer', diagnosis['verification'])
            self.assertEqual(client.post(f"{url}/{diagnosis['run_id']}/hints").status_code, 409)


class OpenReviewTests(unittest.TestCase):
    def setUp(self):
        config = LLMConfig(base_url='https://example.invalid/v1', api_key='secret-for-test', model='deepseek-flash')
        self.workflow = MagicMock(config=config, model_calls=0, model_failures=[])
        self.make_client = self.enterContext(patch('backend.extended_diagnosis.llm.make_client'))
        client = self.make_client.return_value.__enter__.return_value
        self.call = client.chat.completions.create

    def review(self, steps, problem=EVENT_PROBLEM):
        return _model_rows(self.workflow, problem, steps, extract_facts(problem))

    def enhance(self, steps, problem=EVENT_PROBLEM, earlier_rows=()):
        payload = {
            'audit': {'steps': list(earlier_rows) + [
                {'line': line, 'status': 'unverified', 'text': text} for line, text in steps.items()
            ]},
            'case': None, 'textbook': {}, 'first_question': '',
        }
        with patch('backend.extended_diagnosis.audit_step', return_value=None):
            return enhance_diagnosis(self.workflow, payload, problem, [])

    def test_model_semantic_error_confirmed_by_defense_has_verified_textbook_link(self):
        self.call.side_effect = [
            completion(event_review(1)),
            completion(event_review(1, evidence='题干保证互斥与边缘概率为正，交集概率和边缘概率乘积不同。')),
        ]

        result = self.enhance({1: EVENT_STEP})

        self.assertEqual(result['audit']['first_error_line'], 1)
        self.assertEqual(result['audit']['steps'][0]['error_code'], 'event_independence')
        matches = result['textbook']['matches']
        self.assertIn('section-2.4', {row['id'] for row in matches})
        self.assertTrue(all(row['verified'] is True for row in matches))
        self.assertEqual(self.workflow.model_calls, 2)
        first, defense = [request.kwargs['messages'] for request in self.call.call_args_list]
        self.assertIn('OpenAuditor', first[0]['content'])
        self.assertIn('DefenseVerifier', defense[0]['content'])
        self.assertTrue(all(message['role'] in {'system', 'user'} for message in defense))

    def test_defense_accepts_valid_alternative_rejected_by_open_auditor(self):
        text = '先求至少一次不发生的概率，再取补集。'
        self.call.side_effect = [
            completion(event_review(1, text, reason='该步遗漏了全都发生的事件。', evidence='所求事件要求每次都发生。')),
            completion(event_review(1, text, status='green', error_category=None, error_code=None,
                                    reason='至少一次不发生的补集恰是每次都发生。',
                                    evidence='德摩根律把至少一次不发生的补集化为所有事件的交集。')),
        ]

        result = self.enhance({1: text}, '求一组事件全部发生的概率。')

        self.assertEqual(result['audit']['steps'][0]['status'], 'green')
        self.assertIsNone(result['audit']['first_error_line'])

    def test_defense_can_replace_downstream_flag_with_earlier_root_error(self):
        first = {'line': 1, 'status': 'green', 'text': 'A、B 互斥且各自概率为正。', 'reason': '题设条件。'}
        follow_up = '把两个边缘概率相乘，作为交集概率。'
        self.call.side_effect = [
            completion(event_review(3, follow_up)),
            completion(event_review(2), event_review(3, follow_up, status='yellow', error_category='follow_up_error',
                                                      error_code=None, reason='该步继承了上一行的独立性判断。')),
        ]

        result = self.enhance({2: EVENT_STEP, 3: follow_up}, earlier_rows=(first.copy(),))

        self.assertEqual(result['audit']['first_error_line'], 2)
        self.assertEqual(result['audit']['steps'][0], first)
        self.assertNotEqual(result['audit']['steps'][2]['status'], 'red')
        for request in self.call.call_args_list:
            user_message = request.kwargs['messages'][1]
            self.assertIn(first['text'], user_message['content'])

    def test_tool_exchange_preserves_reasoning_and_protects_exact_equality(self):
        equality = '2+2=4'
        self.call.side_effect = [
            completion(
                tool_calls=[
                    math_call('call-evaluate', 'evaluate_math', expression='(1+1)/3'),
                    math_call('call-compare', 'compare_math', lhs='2+2', rhs='4'),
                ],
                reasoning='Compare the submitted expressions.',
            ),
            completion(event_review(1, equality, error_category='algebra_or_numeric',
                                    reason='等号两侧不同。', evidence='两侧可直接对照。', tool_refs=['call-compare'])),
        ]

        result = self.review({1: equality}, '判断算式是否成立。')

        self.assertEqual(result[1]['status'], 'green')
        self.assertIs(result[1]['verified_by_code'], True)
        self.assertEqual(result[1]['audit_source'], 'model_assisted')
        initial = self.call.call_args_list[0].kwargs
        self.assertEqual({'evaluate_math', 'compare_math'}, {tool['function']['name'] for tool in initial['tools']})
        self.assertNotEqual(initial.get('extra_body', {}).get('thinking'), {'type': 'disabled'})
        messages = self.call.call_args_list[1].kwargs['messages']
        self.assertEqual(messages[2]['reasoning_content'], 'Compare the submitted expressions.')
        tool_messages = {msg['tool_call_id']: json.loads(msg['content'])['result']
                         for msg in messages if msg['role'] == 'tool'}
        self.assertEqual(tool_messages['call-evaluate']['exact'], '2/3')
        self.assertIs(tool_messages['call-compare']['equal'], True)
        self.assertEqual(self.call.call_count, 2)

    def test_checks_only_anchored_equalities_and_never_passes_partial_chains(self):
        steps = {1: '无可对应等式', 2: '2+2=5', 3: '2+2=4=F(q)'}
        checks = [
            event_review(1, steps[1], error_category='algebra_or_numeric', reason='等式不成立。',
                         evidence='两侧不同。', check_expr={'lhs': '1', 'rhs': '2'}, tool_refs=['fake-id']),
            event_review(2, steps[2], error_category='algebra_or_numeric', reason='等式不成立。',
                         evidence='两侧不同。', check_expr={'lhs': '2+2', 'rhs': '5'}),
            event_review(3, steps[3], status='green', reason='完整等式成立的概率是 987654321。', evidence='',
                         check_expr={'lhs': '2+2', 'rhs': '4'}),
        ]
        self.call.side_effect = [completion(*checks), completion(checks[1])]

        result = self.review(steps, '检查学生原式。')

        self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'unverified')
        self.assertEqual(result[2]['status'], 'red')
        self.assertIs(result[2]['verified_by_code'], True)
        self.assertEqual(result.get(3, {}).get('status', 'unverified'), 'unverified')

    def test_rejects_invented_numbers_and_unissued_tool_references(self):
        first = event_review(1, reason='计算结果是 987654321。', evidence='准确概率是 987654321。')
        second = event_review(2, tool_refs=['call-unissued'])
        self.call.side_effect = [completion(first, second), completion(second)]

        result = self.review({1: EVENT_STEP, 2: EVENT_STEP}, EVENT_PROBLEM + ' secret-for-test')

        self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'unverified')
        self.assertFalse(result[2].get('verified_by_code'))
        self.assertNotIn('code_conclusion', result[2])
        self.assertNotIn('987654321', json.dumps(result))
        for request in self.call.call_args_list:
            self.assertNotIn('secret-for-test', request.kwargs['messages'][1]['content'])

    def test_unrelated_comparison_cannot_authorize_numeric_red(self):
        text = '3+4=7'
        red = event_review(1, text, error_category='algebra_or_numeric', reason='等号两侧不同。',
                           evidence='工具返回两侧计算值不等。', tool_refs=['call-unrelated'])
        self.call.side_effect = [
            completion(tool_calls=[math_call('call-unrelated', 'compare_math', lhs='1+1', rhs='3')]),
            completion(red),
            completion(red),
        ]

        result = self.review({1: text}, '检查学生原式。')

        self.assertNotEqual(result.get(1, {}).get('status'), 'red')

    def test_missing_model_configuration_returns_without_model_calls(self):
        self.workflow.config = None

        self.assertEqual(self.review({1: EVENT_STEP}), {})

        self.make_client.assert_not_called()

    def test_failed_defense_keeps_confirmed_code_green(self):
        green = event_review(2, '2+2=4', status='green', check_expr={'lhs': '2+2', 'rhs': '4'})
        self.call.side_effect = [completion(event_review(1), green), TimeoutError('simulated outage')]

        result = self.review({1: EVENT_STEP, 2: '2+2=4'})

        self.assertNotEqual(result.get(1, {}).get('status'), 'red')
        self.assertEqual(result[2]['status'], 'green')
        self.assertIs(result[2]['verified_by_code'], True)
        self.assertTrue(self.workflow.model_failures)

    def test_unavailable_defense_keeps_code_red_and_warns_on_qualitative_red(self):
        code_red = event_review(2, '2+2=5', error_category='algebra_or_numeric',
                                check_expr={'lhs': '2+2', 'rhs': '5'})
        malformed = completion()
        malformed.choices[0].message.content = '无效回复'
        failures = (
            ('timeout', [TimeoutError('simulated outage'), TimeoutError('simulated outage')]),
            ('malformed', [malformed, malformed]),
            ('incomplete row', [completion({'line': 1, 'status': 'red'})]),
        )
        for label, defenses in failures:
            with self.subTest(defense=label):
                self.workflow.model_failures.clear()
                self.call.side_effect = [completion(event_review(1), code_red), *defenses]

                result = self.review({1: EVENT_STEP, 2: '2+2=5'})

                self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'yellow')
                self.assertFalse(result[1].get('verified_by_code'))
                self.assertRegex(result[1]['reason'], r'复核|待确认')
                self.assertEqual(result[2]['status'], 'red')
                self.assertIs(result[2]['verified_by_code'], True)
                if label != 'incomplete row':
                    self.assertTrue(self.workflow.model_failures)

    def test_transient_model_failure_retries_request_with_sixty_second_timeout(self):
        self.call.side_effect = [TimeoutError('transient timeout'), completion(event_review(1)), completion(event_review(1))]

        result = self.review({1: EVENT_STEP})

        self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'red')
        self.assertFalse(self.workflow.model_failures)
        self.make_client.assert_called_once_with(self.workflow.config, timeout=60)
        retry, again, defense = [call.kwargs['messages'] for call in self.call.call_args_list]
        self.assertEqual(retry, again)
        self.assertIn('DefenseVerifier', defense[0]['content'])

    def test_reasons_keep_student_numbers_tool_values_and_structural_notation(self):
        earlier = {'line': 1, 'status': 'green', 'text': '先记下 0.37，再核对 5!。'}
        reason = '前面写了 0.37，保留 α/2 与 z-1。5! 的计算结果为 120，正态累积分布值约为 0.5。最终值 987654321 仍需核对定义域。'
        row = event_review(2, status='yellow', reason=reason, tool_refs=['factorial', 'normal'])
        self.call.side_effect = [
            completion(tool_calls=[
                math_call('factorial', 'evaluate_math', expression='factorial(5)'),
                math_call('normal', 'evaluate_math', expression='norm_cdf(0)'),
            ]),
            completion(row),
        ]

        result = self.enhance({2: EVENT_STEP}, earlier_rows=(earlier,))['audit']['steps'][1]

        self.assertEqual(result['status'], 'yellow')
        for retained in ('0.37', 'α/2', 'z-1', '5!', '120', '0.5', '最终值', '仍需核对定义域。'):
            with self.subTest(retained=retained):
                self.assertIn(retained, result['reason'])
        self.assertNotIn('987654321', result['reason'])

    def test_quote_matches_equivalent_latex_and_unicode_notation(self):
        problem = '使用卡方统计量进行右尾检验，写出拒绝条件。'
        text = r'拒绝条件是 $\chi^2 \leq c$。'
        assessment = event_review(1, text, error_category='df_or_rejection_region', error_code='test_critical_tail',
                                  student_quote='χ² ≤ c', reason='该步把拒绝域写成左尾。',
                                  evidence='题干要求右尾，应比较统计量是否大于临界值。')
        self.call.side_effect = [completion(assessment), completion(assessment)]

        result = self.review({1: text}, problem)

        self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'red')
        self.assertFalse(result[1].get('verified_by_code'))

    def test_malformed_quote_can_ground_a_short_span_from_the_same_line(self):
        problem = '使用卡方统计量进行右尾检验，写出拒绝条件。'
        text = r'$\chi^2 \leq c$ 时拒绝原假设。'
        assessment = event_review(1, text, error_category='df_or_rejection_region', error_code='test_critical_tail',
                                  student_quote='拒绝条件：χ² ≤ c', reason='该步把拒绝域写成左尾。',
                                  evidence='题干要求右尾，应比较统计量是否大于临界值。')
        self.call.side_effect = [completion(assessment), completion(assessment)]

        result = self.review({1: text}, problem)

        self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'red')

    def test_translated_integral_comparison_supports_code_backed_red(self):
        text = r'$\int_{0}^{1} \frac{t^2}{2}\,\mathrm{d}t = \frac{1}{3}$'
        assessment = event_review(1, text, error_category='algebra_or_numeric', error_code=None,
                                  reason='积分与右侧所写结果不同。', evidence='工具验算了学生等式的左右两侧。',
                                  tool_refs=['check-integral'])
        self.call.side_effect = [
            completion(tool_calls=[math_call('check-integral', 'compare_math',
                                             lhs='integrate(t**2/2,(t,0,1))', rhs='Rational(1,3)')]),
            completion(assessment),
            completion(assessment),
        ]

        result = self.review({1: text}, '计算给定积分。')

        self.assertEqual(result.get(1, {}).get('status', 'unverified'), 'red')
        self.assertIs(result[1]['verified_by_code'], True)

    def test_translated_integral_does_not_accept_a_binding_conflicting_with_the_problem(self):
        text = r'$\int_{0}^{n} t\,\mathrm{d}t = 2$'
        assessment = event_review(1, text, error_category='algebra_or_numeric', error_code=None,
                                  reason='积分与右侧所写结果不同。', evidence='工具验算了两侧。',
                                  tool_refs=['check-integral'])
        self.call.side_effect = [
            completion(tool_calls=[math_call('check-integral', 'compare_math', lhs='integrate(t,(t,0,n))',
                                             rhs='2', bindings={'n': 1})]),
            completion(assessment),
            completion(assessment),
        ]

        result = self.review({1: text}, r'已知 $n=2$，求给定积分。')

        self.assertNotEqual(result.get(1, {}).get('status'), 'red')

    def test_unrelated_comparison_cannot_keep_integral_red_when_defense_is_unavailable(self):
        text = r'$\int_{0}^{1} \frac{t^2}{2}\,\mathrm{d}t = \frac{1}{6}$'
        assessment = event_review(1, text, error_category='algebra_or_numeric', error_code=None,
                                  reason='积分与右侧所写结果不同。', evidence='工具验算了两侧。',
                                  tool_refs=['unrelated-comparison'])
        self.call.side_effect = [
            completion(tool_calls=[math_call('unrelated-comparison', 'compare_math', lhs='1+1', rhs='3')]),
            completion(assessment),
            TimeoutError('simulated outage'),
            TimeoutError('simulated outage'),
        ]

        result = self.review({1: text}, '计算给定积分。')

        self.assertIn(result.get(1, {}).get('status', 'unverified'), ('yellow', 'unverified'))


if __name__ == '__main__':
    unittest.main()
