"""Build public submissions and separate, code-checked reference labels before diagnosis."""

from hashlib import sha256
import json
from pathlib import Path

from scipy import stats
import sympy as s


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = '概率论与数理统计同步训练_全册题目及标准答案.pdf'
PAPERS = {2017: '深圳/17-概率论-深圳-试题.pdf', 2021: '深圳/21-概率论-深圳-试题.pdf'}


def sources(year, page, exercise):
    return {'document': PAPERS[year] if year else TRAIN, 'page': page, 'exercise': exercise,
            'kind': '深圳真题' if year else '同步训练'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, content):
    (HERE / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build():
    public, gold = {}, {}

    def question(chapter, slot, source, topic, problem, reference, wrong, line, why, alternate=None):
        def entry(suffix, steps, first_error_line, rationale):
            case_id = f'H{chapter}{slot}{suffix}'
            public[case_id] = {'id': case_id, 'problem': problem, 'steps': steps}
            gold[case_id] = {'id': case_id, 'chapter': chapter, 'source': source, 'topic': topic,
                             'provenance': '正确另解' if first_error_line is None else '重建错解',
                             'first_error_line': first_error_line, 'rationale': rationale,
                             'code_reference': {k: str(v) for k, v in reference.items()}}

        entry('W', wrong, line, why)
        if alternate:
            entry('A', alternate[0], None, alternate[1])

    R = s.Rational
    x, y, z, a = s.symbols('x y z a', real=True)
    t, lam = s.symbols('t lambda', positive=True)
    n = s.symbols('n', integer=True, positive=True)
    waiting = 2 * s.integrate(1 - x - R(1, 2), (x, 0, R(1, 2)))
    assert waiting == R(1, 4)
    question(1, 1, sources(2021, 1, '2021-F2'), '几何概型·漏掉对称区域',
             '两人约好早上8时至9时之间会面，各自的到达时刻独立且在该小时内均匀。求先到者要等对方半小时以上的概率。',
             {'probability': waiting}, [
                 '设 U、V 是从8点起算的到达时间，以小时为单位，(U,V) 在单位正方形内均匀。',
                 '等待至少半小时，只需 U≥V+1/2。',
                 '所求概率是一个直角三角形的面积，即 1/2×(1/2)^2=1/8。'], 2,
             '先到的人可以是任意一方，还要加上 V≥U+1/2 的区域，两块区域互不相交。',
             (['令 L=min(U,V)，L 的密度是 2(1-l)，0<l<1。',
               '给定 L=l，较晚时刻在 (l,1) 上均匀。若 l<1/2，等够半小时的条件概率为 (1/2-l)/(1-l)，否则为 0。',
               '因此概率为 ∫_0^{1/2} 2(1-l)·(1/2-l)/(1-l) dl=1/4。'],
              '用先到时刻的边缘密度及后到时刻的条件密度积分。'))

    word_prob = s.factorial(2)**2 / s.factorial(7)
    assert word_prob == R(1, 1260)
    question(1, 2, sources(None, 4, '训练1.5'), '排列计数·重复对象',
             '把 C、C、E、E、I、N、S 七个字母随机排成一行，求恰好拼成 SCIENCE 的概率。',
             {'probability': word_prob}, ['先把两张 C 和两张 E 分别编号。',
                                          '这样共有 7! 种等可能排法。',
                                          '拼成 SCIENCE 的有利排法只有 1 种。',
                                          '因此概率为 1/7!=1/5040。'], 3, '标号样本空间里有 2!×2! 种有利排法。')

    p, q = R(1, 3), R(2, 3)
    win, fourth = p / (1 - q*q), q**3*p
    assert (win, fourth) == (R(3, 5), R(8, 81))
    question(2, 1, sources(2021, 1, '2021-F3'), '重复试验·轮流时序',
             '同一枚非均匀硬币正面概率为1/3，各次投掷独立。甲、乙轮流掷，甲先投，首次出现正面者获胜并停止。求恰在第4次停止的概率及甲获胜概率。',
             {'fourth': fourth, 'first_player_wins': win},
             ['记正、反面概率分别为 p=1/3、q=2/3。',
              '恰好在第4次停止的概率为 q^3*p=8/81。',
              '计算甲胜：甲每次投掷前只需比上一轮多等一次反面，故 P(甲胜)=p+q*p+q^2*p+… 。',
              '求和得 P(甲胜)=p/(1-q)=1。'], 3, '甲只能在奇数次胜出，相邻甲的尝试间要多经过两个未出现正面的投掷。',
             (['恰第4掷停止需前三次反面、第四次正面，概率为 (2/3)^3·(1/3)=8/81。',
               '以甲乙各一次为一轮。有胜负的轮里，甲胜对应正面，乙胜对应先反后正。两事件概率之比为 1/3 : 2/9 = 3 : 2。',
               '反反只会回到同一个起点。最终有胜负的概率为1，所以甲赢的概率为 3/(3+2)=3/5。'],
              '用决定胜负那一轮的条件赔率，而非直接对每个胜出时刻求和。'))

    count = s.solve(6*(16+n) - 10*(6+n), n)[0]
    assert count == 9
    question(2, 2, sources(None, 19, '训练2.11'), '条件概率·混淆交事件与条件',
             '一个教室有4名一年级男生、6名一年级女生、6名二年级男生和若干名二年级女生。随机选一人时，性别与年级独立，求二年级女生人数。',
             {'second_year_girls': count}, ['设二年级女生有 n 人，A 表示一年级，B 表示女生。',
                                            '全班共有 16+n 人。',
                                            'P(A)=10/(16+n)，P(B)=(6+n)/(16+n)。',
                                            'A、B 同时发生表示一年级女生，所以 P(A∩B)=6/(6+n)。',
                                            '再令 6/(6+n)=10*(6+n)/(16+n)^2。'],
             4, '分母应为全班人数；6/(6+n) 是给定女生后为一年级的条件概率。')

    poisson_zero = s.exp(-lam*t)
    cdf = 1 - poisson_zero
    assert s.diff(cdf,t) == lam*poisson_zero
    question(3, 1, sources(2021, 9, '2021-D9(1)'), '分布函数·把生存概率当累计概率',
             '设设备前 t 小时内的故障次数 N(t) 服从参数 λt 的泊松分布（λ>0）。令 X 为从启动至第一次故障的等待时间，求 X 的分布。',
             {'cdf_for_positive_t': cdf, 'density_for_positive_t': s.diff(cdf,t)},
             ['t>0 时，只要设备到 t 还没发生故障，就计入累计概率，即 F_X(t)=P(N(t)=0)。',
              '根据泊松分布，P(N(t)=0)=e^(-λt)。', '所以 F_X(t)=e^(-λt)，t>0。'],
             1, '零次故障是等待超过 t 的事件。累计概率应取其补事件。',
             (['对 t>0，{X≤t}={N(t)≥1}。', '把泊松分布在 k=1,2,… 的概率相加，得 e^(-λt)·Σ_{k=1}^∞(λt)^k/k!。',
               '用指数级数，F_X(t)=1-e^(-λt)；t≤0 时 F_X(t)=0，所以 X 服从率为 λ 的指数分布。'],
              '直接对至少一次故障的泊松概率求和。'))

    sd = 24 / stats.norm.isf(.023)
    central = stats.norm.cdf(12/sd) - stats.norm.cdf(-12/sd)
    assert sd > 0 and .68 < central < .69
    question(3, 2, sources(None, 35, '训练3.15'), '正态分布·上下尾换算',
             '某地考生外语分数近似服从正态分布，均值72分，96分及以上占2.3%。求落在60至84分之间的概率。',
             {'standard_deviation': sd, 'probability': central}, ['设 σ>0，由 P(X≥96)=0.023 得 Φ((96-72)/σ)=0.023。',
                 '查这个累计概率对应的标准正态分位数。', '再用这个分位数求 σ 并计算 P(60≤X≤84)。'],
             1, '给定的是右尾0.023，标准正态分布函数为左尾，对应累计概率为0.977。')

    marginal = s.integrate(15*x*x*y, (y,x,1))
    tail = s.integrate(marginal, (x,R(1,3),1))
    assert tail == R(74,81)
    assert s.integrate(5*y**4*(1-(R(1,3)/y)**3),(y,R(1,3),1)) == tail
    question(4, 1, sources(2021, 5, '2021-D5'), '联合密度·积分域方向',
             '已知 0<y<1 时 f_Y(y)=5y^4，其他为0。给定 Y=y 时，0<x<y 上 f_{X|Y}(x|y)=3x^2/y^3，其他为0。求联合密度、X 的边缘密度及 P(X>1/3)。',
             {'marginal_on_0_1': marginal, 'probability': tail}, ['相乘得联合密度 f_{X,Y}(x,y)=15x^2*y，0<x<y<1，其他为0。',
                  '固定 0<x<1，X 的边缘密度 f_X(x)=∫_0^x 15x^2*y dy。',
                  '由此得 f_X(x)=15*x^4/2，然后在 x 从 1/3 到 1 上积分。'], 2,
             '固定 x 后必须有 y>x，积分应从 x 到 1。',
             (['相乘得 f_{X,Y}(x,y)=15x^2*y，0<x<y<1，其他为0。',
               '积分得 f_X(x)=∫_x^1 15x^2*y dy=(15/2)*x^2*(1-x^2)，0<x<1，其他为0。',
               '概率改按 Y 条件计算：y≤1/3 时尾概率为0；y>1/3 时 P(X>1/3 | Y=y)=1-(1/(3*y))^3。',
               '对条件概率取平均：∫_{1/3}^1 5*y^4*(1-1/(27*y^3))dy=74/81。'],
              '尾概率直接对给定 Y 的分布取期望。'))

    f_left = s.expand(s.integrate(4*x*(z-x),(x,0,z)))
    f_right = s.expand(s.integrate(4*x*(z-x),(x,z-1,1)))
    assert s.integrate(f_left,(z,0,1)) + s.integrate(f_right,(z,1,2)) == 1
    question(4, 2, sources(None, 55, '训练4.20'), '卷积·分段积分限',
             '联合密度 f(x,y)=4xy（0≤x≤1，0≤y≤1），其他为0。求 Z=X+Y 的密度。',
             {'density_0_to_1': f_left, 'density_1_to_2': f_right},
             ['令 z=x+y，固定 z 后有 f_Z(z)=∫ f(x,z-x) dx。',
              '积分区间由 0≤x≤1 且 0≤z-x≤1 决定。',
              '对所有 0<z<2，积分都从 x=0 到 min(z,1)。',
              '因此 1<z<2 时 f_Z(z)=∫_0^1 4x(z-x)dx=2z-4/3。'],
             3, '对 1<z<2，下界为 z-1。遗漏它会纳入 y>1 的区域。')

    pv = s.symbols('Bernoulli_variance', positive=True)
    cov = n * pv * s.Matrix([[1,-1],[-1,1]])
    rho = s.simplify(cov[0,1] / s.sqrt(cov[0,0]*cov[1,1]))
    assert rho == -1 and cov*s.Matrix([1,1]) == s.zeros(2,1)
    question(5, 1, sources(2017, 2, '2017-C4'), '相关系数·误判同一试验的计数独立',
             '将一枚非退化硬币独立重复掷 n 次（n≥1），X、Y 分别为正面和反面次数。求二者的相关系数。',
             {'correlation': rho}, ['各次投掷相互独立，所以两个计数 X 和 Y 相互独立。',
                                    '用独立性得 Cov(X,Y)=0。', '相关系数为0。'],
             1, '投掷之间的独立不能推出基于同一批投掷的两个计数独立。Y=n-X。')

    exact_binomial = sum(s.binomial(100,k)*R(1,5)**k*R(4,5)**(100-k) for k in range(14,31))
    cc = stats.norm.cdf((30.5-20)/4) - stats.norm.cdf((13.5-20)/4)
    assert abs(float(exact_binomial)-cc) < .014
    question(5, 2, sources(None, 77, '训练5.30'), '中心极限定理·标准差和连续性修正',
             '盗窃占某保险公司索赔户的20%。把随机抽查的100户视为独立同分布试验，X 为其中被盗索赔的户数。求 P(14≤X≤30)，可以用正态近似。',
             {'exact_probability': s.N(exact_binomial,12), 'continuity_corrected_approximation': cc},
             ['X∼B(100,0.2)，E(X)=20，D(X)=16。',
              '按中心极限定理，以方差作为分母，Z=(X-20)/16 近似服从 N(0,1)。',
              '因此概率近似为 Φ(10/16)-Φ(-6/16)。'], 2, '标准化分母应为 √16=4。',
             (['X∼B(100,0.2)，均值20，标准差4。', '用连续性修正，整数事件 14≤X≤30 对应正态近似的区间 [13.5,30.5]。',
               '故概率近似为 Φ((30.5-20)/4)-Φ((13.5-20)/4)=Φ(2.625)-Φ(-1.625)。'],
              '连续性修正是合法且更精细的正态近似，没有把近似写成精确等式。'))

    mu, var = s.symbols('mu variance', real=True)
    moments = s.solve([(mu-5)/5, var/(4*25)-1], (mu,var))
    assert moments == {mu: 5,var: 100}
    question(6, 1, sources(2021, 1, '2021-F7'), '抽样分布·错把均值方差当总体方差',
             'X1,…,X4 是来自正态总体 N(μ,σ²) 的样本，样本均值记为 Xbar，已知 (Xbar-5)/5 服从标准正态分布。求 μ、σ²。',
             {'mean': moments[mu], 'population_variance': moments[var]}, ['样本均值的方差就是总体方差，即 D(Xbar)=σ²。',
                   '令 Z=(Xbar-5)/5，则 Xbar=5+5Z，所以 E(Xbar)=5，D(Xbar)=25。',
                   '结论 μ=5，σ²=25。'], 1, '4 个独立观测的样本均值方差为 σ²/4。',
             (['令 Y_i=(X_i-5)/5，则 4 个 Y_i 独立同分布，且 Ybar=(Xbar-5)/5∼N(0,1)。',
               'Ybar 的特征函数是 [exp(i*t*(μ-5)/20-σ²*t^2/800)]^4。',
               '与 exp(-t^2/2) 比较一次项与二次项，得 μ=5、σ²=100。'],
              '在特征函数上比较正态分布的线性和二次系数。'))

    weights = s.eye(4) - s.ones(4,4)/4
    assert weights.rank() == 3 and weights**2 == weights
    assert s.simplify((1+1/n)*n/(n-1)*(n-1)/(n+1)) == 1
    question(6, 2, sources(None, 87, '训练6.6'), '抽样分布·中心化后的卡方自由度',
             'X1,…,X_{n+1} 来自 N(μ,σ²) 的独立样本，n≥2。以头 n 个观测定义 Xbar=(ΣX_i)/n、S*²=Σ(X_i-Xbar)^2/n。求 T=(X_{n+1}-Xbar)/S*·sqrt((n-1)/(n+1)) 的分布。',
             {'distribution': 't(n-1)', 'centered_matrix_rank_at_n4': weights.rank()}, ['X_{n+1}-Xbar 服从 N(0, σ²*(1+1/n))。',
                  '令 V=n*S*²/σ²。', '离差平方和有 n 项，故 V 服从 χ²(n)。',
                  '再把分子标准化，写成正态变量与卡方变量平方根之比。'],
             3, 'n 个离差的和为零，只有 n−1 个独立正态方向。')

    v, ss = s.symbols('v ss', positive=True)
    ll = -n*s.log(v)/2 - ss/(2*v)
    optimum = s.solve(s.diff(ll,v),v)[0]
    assert optimum == ss/n and s.simplify(s.diff(ll,v,2).subs(v,optimum)) < 0
    question(7, 1, sources(2021, 7, '2021-D7(2)'), '极大似然·无偏估计替代最大值',
             '对数正态总体的密度为 f(x;μ,σ²)=[1/(xσ√(2π))]exp(-(ln x-μ)^2/(2σ²))，x>0，其他为0。给定来自该总体的一组独立样本（至少两个不同观测），求 μ、σ² 的极大似然估计。',
             {'mu_hat': 'mean(log(X_i))', 'variance_hat_in_terms_of_residual_sum_ss': optimum},
             ['令 Y_i=ln X_i，X 的似然与 Y 的正态似然只差一个与 μ、σ² 无关的因子。',
              '最大化关于 μ 的部分得到 μhat=Ybar。',
              '估计了 μ 并损失一个自由度，所以最大化似然得到 σ²hat=Σ(Y_i-Ybar)^2/(n-1)。'], 3,
             '损失一个自由度决定无偏校正；解对数似然关于 σ² 的导数方程得到分母 n。')

    lo, hi = s.symbols('lo hi', real=True)
    width = s.simplify(2*(hi - (lo+hi)/2))
    assert width == hi-lo
    question(7, 2, sources(None, 91, '训练7.3，极大似然部分'), '极大似然·依赖参数的取值范围',
             '总体在 [θ1,θ2] 上均匀，θ1<θ2。给出 n 个独立样本，至少两个观测值不同。求两端点的极大似然估计。',
             {'lower_hat': 'min(X_i)', 'upper_hat': 'max(X_i)', 'minimum_width': width},
             ['记 a=min(x_i)，b=max(x_i)。若 θ1≤a 且 θ2≥b，似然为 (θ2-θ1)^(-n)；否则为0。',
              '要使似然最大，应尽量增大区间长度以包含样本。',
              '因此端点越向外移越好，没有有限的极大似然估计。'], 2,
             '在非零似然区域，似然随区间长度严格减小，必须找最窄的可行区间。',
             (['把区间写为中心 c 与半宽 h。要有非零似然，h≥max_i |x_i-c|。',
               '由 b-a≤|b-c|+|a-c|≤2h 得 h≥(b-a)/2。取 c=(a+b)/2 时该下界可达。',
               '最小可行半宽恰使 (2h)^(-n) 最大，因此估计区间为 [a,b]。'],
              '把端点优化改写为最小化最大偏差，再以三角不等式证明可达。'))

    t_obs = 14*R('.025')**2/R('.0004')
    chi_p = 2*min(stats.chi2.cdf(float(t_obs),14), stats.chi2.sf(float(t_obs),14))
    assert t_obs == R(175,8) and chi_p > .05
    question(8, 1, sources(None, 99, '训练8.4'), '方差检验·双侧只检上尾',
             '从正态总体的一批轴料中抽取15件，测得椭圆度样本标准差 s=0.025。以 α=0.05 检验总体方差与 0.0004 是否有显著差别。',
             {'statistic': t_obs, 'two_sided_p': chi_p, 'reject': False},
             ['H0: σ²=0.0004；H1: σ²≠0.0004。H0 下 T=(n-1)S²/0.0004 服从 χ²(14)。',
              '拒绝域只取右尾 T>c，令 P(χ²(14)>c)=0.05。',
              '代入得 T=21.875，用这个临界值比较。'], 2,
             '备择为双侧，要同时考虑两端，等尾方案每侧分配 α/2。')

    ratio = R('.345')/R('.357')
    f_cdf = stats.f.cdf(float(ratio),5,8)
    rev_cdf = stats.f.cdf(float(1/ratio),8,5)
    f_p = 2*min(f_cdf,1-f_cdf)
    assert abs(f_cdf+rev_cdf-1) < 1e-12 and f_p > .05
    question(8, 2, sources(None, 100, '训练8.6'), '双总体方差检验·比值顺序与自由度',
             '从两台机床分别取相互独立的正态样本，样本量6和9，样本方差0.345和0.357。以 α=0.05 检验两台机床的总体方差是否相同。',
             {'statistic_sample1_over_sample2': ratio, 'df_in_that_order': '(5, 8)', 'two_sided_p': f_p, 'reject': False},
             ['以 H0: σ1²=σ2² 对 H1: σ1²≠σ2²，取 F=S1²/S2²。',
              '第一组样本量6、第二组9，所以 F 在 H0 下服从 F(8,5)。',
              '代入观测值 0.345/0.357=115/119，与该分布的两侧分位数比较。'], 2,
             '分子用第一组，故分子自由度为5，分母自由度为8。',
             (['H0: σ1²=σ2²；H1: σ1²≠σ2²。先用第二组作分子，令 R=S2²/S1²。',
               'H0 下 R∼F(8,5)，观测值 r=0.357/0.345=119/115。',
               '双侧 p=2·min(P(F(8,5)≤r),P(F(8,5)≥r))，大于0.05，故不拒绝 H0。'],
              '可交换分子分母，同时交换自由度。用双侧 p 值替代原书的临界值比较。'))

    assert len(public) == len(gold) == 24
    assert len({row['problem'] for row in public.values()}) == 16
    assert all(sum(row['chapter'] == ch for row in gold.values()) == 3 for ch in range(1,9))
    return list(public.values()), list(gold.values())


if __name__ == '__main__':
    if (HERE / 'freeze.json').exists():
        raise SystemExit('Holdout is already frozen.')
    public, gold = build()
    old = json.loads((ROOT / 'eval/hit_probbench/cases.json').read_text(encoding='utf-8-sig'))
    if isinstance(old, dict):
        old = old['cases']
    old_ids = {row['source'].get('item_id') for row in old}
    old_training = {(row['source'].get('chapter'),row['source'].get('exercise')) for row in old}
    for row in gold:
        src = row['source']
        exam_id = src['exercise'].split('(')[0]
        assert exam_id not in old_ids
        if src['kind'] == '同步训练':
            exercise = int(src['exercise'].split('，')[0].split('.')[-1])
            assert (row['chapter'], exercise) not in old_training
    save('inputs.json', public)
    save('gold.json', gold)
    save('freeze.json', {name: digest(HERE / name) for name in ('build_cases.py','inputs.json','gold.json')})
