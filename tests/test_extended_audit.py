import unittest

from backend.extended_audit import audit_step, extract_facts, public_facts, relation_pairs, verify_expression


class ExtendedAuditTests(unittest.TestCase):
    def test_covariance_and_chebyshev_recheck_in_the_photo_shape(self):
        facts = extract_facts(r'例1：$EX=2$，$EY=3$，$DX=4$，$DY=16$，$E[XY]=14$，求$P(|3X-2Y|\geq 3)$')
        self.assertEqual(public_facts(facts)['Cov(X,Y)'], '8')
        self.assertEqual(public_facts(facts)['E(X^2)'], '8')
        self.assertIs(facts['zero_covariance'], False)
        steps = [
            '① 解：E(3X-2Y)=0。',
            '$D(3X-2Y)=9D(X)+4D(Y)=100$',
            r'$P(\big|3X-2Y\big|-E(3X-2Y)\big|\geq 3)\leq \frac{D(3X-2Y)}{3^2}=\frac{100}{9}$',
        ]
        audited = [audit_step(step, facts) for step in steps]
        self.assertEqual([row['status'] for row in audited], ['green', 'red', 'red'])
        first_error = next(i for i, row in enumerate(audited, 1) if row['status'] == 'red')
        self.assertEqual(first_error, 2)
        self.assertEqual(audited[0]['checked_value'], '0')
        self.assertEqual(audited[1]['error_code'], 'variance_additivity')
        self.assertIn('Cov(X,Y)=8', audited[1]['reason'])
        self.assertEqual(audited[1]['checked_value'], '4')
        self.assertIn('竖线', audited[2]['reason'])
        self.assertIn('100/9', audited[2]['reason'])
        self.assertEqual(audited[2]['checked_value'], '4/9')

    def test_representative_errors_across_chapters(self):
        cases = [
            ('', 'P(A)=5/4', 'probability_bound', 'red'),
            ('', 'P(A∪B)=P(A)+P(B)', 'probability_addition', 'yellow'),
            ('A与B独立，P(A)=0.2，P(B)=0.4', 'P(A∪B)=P(A)+P(B)', 'probability_addition', 'red'),
            ('A与B互斥，P(A)=0.2，P(B)=0.4', 'A与B互斥所以独立', 'event_independence', 'red'),
            ('P(A)=0.5，P(B)=0.4，P(AB)=0.2', 'P(A|B)=P(B|A)=0.4', 'conditional_direction', 'red'),
            ('P(B)=0.5，P(A|B)=0.4', 'P(AB)=P(A|B)', 'conditional_multiplication', 'red'),
            ('已知概率密度', '∫_0^1 3x dx = 1', 'density_normalization', 'red'),
            ('X服从E(2)，求均值', 'E(X)=2', 'exponential_mean', 'red'),
            ('X~E(λ)，求方差', 'D(X)=λ^2', 'exponential_mean', 'red'),
            ('X~N(μ,σ^2)', 'Z=(X-μ)/σ^2', 'normal_standardization', 'red'),
            ('X~N(0,1)，Y=X^2', 'F_Y(y)=P(X<=sqrt(y))', 'transform_branches', 'red'),
            ('Y=X^2', 'f_Y(y)=f_X(sqrt(y))', 'inverse_jacobian', 'red'),
            ('', 'D(3X)=3D(X)', 'variance_additivity', 'red'),
            ('', 'D(X-Y)=D(X)-D(Y)', 'variance_additivity', 'red'),
            ('', 'D(3X+1)=9D(X)+1', 'variance_additivity', 'red'),
            ('', 'D(3X-2Y)=9D(X)+4D(Y)+12Cov(X,Y)', 'variance_additivity', 'red'),
            ('DX=4，DY=16', 'D(3X-2Y)=9D(X)+4D(Y)', 'variance_additivity', 'yellow'),
            ('', 'P(|Z-E(Z)|≥ε)≤D(Z)/ε', 'chebyshev_bound', 'red'),
            ('应用中心极限定理', 'Z=(Xbar-μ)/(σ/n)', 'clt_standard_error', 'red'),
            ('单样本，正态总体方差未知', '用z临界值构造置信区间', 'unknown_variance_z', 'red'),
            ('单样本正态总体，n=12', 't分布自由度=n', 'wrong_degrees_of_freedom', 'red'),
            ('比较两个正态总体的方差，n1=8，n2=12', 'F分布自由度=(n1,n2)', 'wrong_degrees_of_freedom', 'red'),
            ('双侧假设检验，α=0.05', '拒绝域：|Z|>z_{α}', 'test_critical_tail', 'red'),
            ('假设检验', 'p=0.12>α=0.05，所以拒绝原假设', 'p_value_definition', 'red'),
        ]
        for problem, step, code, status in cases:
            with self.subTest(step=step):
                report = audit_step(step, extract_facts(problem))
                self.assertIsNotNone(report)
                self.assertEqual((report['error_code'], report['status']), (code, status))

    def test_chains_verify_each_segment_and_do_not_treat_bound_as_probability_value(self):
        facts = extract_facts('EX=2，EY=3，DX=4，DY=16，ρ=1')
        self.assertEqual(public_facts(facts)['Cov(X,Y)'], '8')
        self.assertEqual(relation_pairs('解：(1) 2=1+1≤3。'), [('2', '=', '1+1'), ('1+1', '≤', '3')])
        self.assertEqual(audit_step('2=1+1≤3', facts)['status'], 'green')
        self.assertIn('第 2 段', audit_step('2=1+1=4', facts)['reason'])
        self.assertEqual(audit_step('P(|3X-2Y|≥3)≤D(3X-2Y)/ε^2=4/9', facts)['status'], 'green')
        result = audit_step('P(|3X-2Y|≥3)≤D(3X-2Y)/ε^2=100/9', facts)
        self.assertIn('超过 1', result['reason'])
        self.assertEqual(result['checked_value'], '4/9')
        self.assertIsNone(audit_step('P(A)≤100/9', facts))
        self.assertIsNone(audit_step('P(A∪B|C)=1/2', facts))

    def test_model_expression_gate_only_returns_definite_results(self):
        facts = extract_facts('给定 x=3')
        self.assertEqual(verify_expression('2*x', '6', facts)['status'], 'green')
        self.assertEqual(verify_expression('2*x', '5', facts)['status'], 'red')
        self.assertIsNone(verify_expression('y', '3', facts))
        self.assertIsNone(verify_expression('x*x/x', 'x', extract_facts('')))
        self.assertIsNone(verify_expression('__import__("os").system("test")', '1', facts))
        self.assertIsNone(verify_expression('999**999999', '1', facts))


if __name__ == '__main__':
    unittest.main()
