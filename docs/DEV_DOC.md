# 哈工大（深圳）《概率论与数理统计》学习工作台 — 开发与架构文档

> 面向课程助教、导师评审与后续二次开发维护者  
> 代码基准：主干版本 `v1.1`（Phase 1–7 + UI/UX 波次 A/B + 开放题扩展审计与双阶段复核 + `math_sandbox`）

---

## 1. 技术栈与核心选型

| 层级 | 选用技术与版本约束 | 选型原因与职责边界 |
|---|---|---|
| **后端框架** | Python 3.14 + FastAPI + Pydantic v2 + Uvicorn | 轻量化本地服务，强校验输入 Schema（`extra="forbid"`、Strict 字段约束），无重型 Agent 框架依赖。 |
| **符号与数值引擎** | `SymPy` + `SciPy` + `NumPy` | 承担全部代数等价判断、概率解析值、分位数、蒙特卡洛抽样 Wilson 95% CI、Shapiro–Wilk / Levene / Mann–Whitney U 计算；**大模型禁止口算最终数字**。 |
| **文档与视觉引擎** | `PyMuPDF`（`fitz`）+ Edge/Chrome Headless + OpenAI SDK（`deepseek-flash`） | `PyMuPDF` 负责扫码教材按需 144 DPI PNG 切片、多页手写 PDF 拆页与矢量 PDF 汉化页眉/页码加注；Headless 浏览器配合本地 KaTeX 渲染离线矢量 A4 PDF；OpenAI SDK 统一走 `.env` 访问文本与视觉模型。 |
| **数据持久化** | 单机 SQLite（`data/app.db`，支持 `HIT_DB_PATH` 隔离测试） | 零外部数据库依赖；9 张封存核心表 + 4 张独立扩展表。 |
| **前端界面** | React 19 + TypeScript + Vite 7 + KaTeX + ECharts + `@fontsource` | 原生 CSS Token 体系（浅色精装 / 暗黑工艺双主题 + 同心圆角）；所有字体与 KaTeX 资源本地随包构建，无第三方 CDN 依赖。 |

---

## 2. 系统总体架构

```mermaid
flowchart TD
    UI["React 19 + TS 三栏工作台 (Vite 5173)"] -->|/api 代理| API["FastAPI 后端应用 (backend/main.py, 8000)"]

    subgraph Core["诊断与计算内核（受 Phase 7 封存哈希保护）"]
        Agents["多/单 Agent 编排<br/>backend/agents.py"]
        Audit["逐行符号审计<br/>backend/tools/symbolic_audit.py"]
        Verify["解析×模拟双校验<br/>backend/tools/dual_verify.py"]
        Teach["题型/提示/无提示变式<br/>backend/teaching.py"]
        Book["已核对教材检索<br/>backend/tools/textbook.py"]
    end

    subgraph Ext["教学闭环与零侵入扩展模块"]
        ExtDiag["开放题扩展审计与双阶段复核<br/>extended_diagnosis.py / extended_audit.py / math_sandbox.py"]
        Mistakes["错题本与手册导出<br/>backend/mistakes.py"]
        Pitfalls["易错卡与章节归类<br/>backend/pitfalls.py / chapter_classifier.py"]
        OCR["题目/推导/错题识图<br/>backend/problem_ocr.py"]
        Exam["70分制卷/暂停与提前结束/手写批改<br/>backend/exam*.py / handwritten_exam.py"]
        PDF["离线矢量 A4 PDF 引擎<br/>backend/pdf_export.py"]
        Labs["实验室/改字仪/统计罗盘与CSV体检<br/>backend/tools/*"]
    end

    API --> Core
    API --> Ext
    Core --> DB[("SQLite data/app.db<br/>9 核心表 + 4 扩展表")]
    Ext --> DB
    OCR -->|OpenAI SDK| LLM["外部视觉/推理模型<br/>(.env 配置)"]
    Agents -->|OpenAI SDK| LLM
    PDF -->|Local KaTeX + Edge + PyMuPDF| A4["标准 A4 PDF 输出"]
```

---

## 3. 仓库目录结构与资产边界

```text
d:\概率论\
├── backend/                     # FastAPI 应用、核心计算工具与 SQLite 持久化
│   ├── main.py                  # 应用工厂 create_app()、原书切片与路由装配
│   ├── llm.py                   # .env 读取与 OpenAI 兼容客户端
│   ├── agents.py                # 多 Agent(Planner/Tutor/Verifier/Assessor) 与公平单 Agent
│   ├── extended_diagnosis.py    # 开放题路由包装、OpenAuditor + DefenseVerifier 双阶段审查
│   ├── extended_audit.py        # 离线确定性扩展规则（连等式、线性方差、切比雪夫、Ch.1–8）
│   ├── math_sandbox.py          # AST 白名单 SymPy/SciPy 常驻隔离子进程沙箱
│   ├── teaching.py              # 预置错因病例库、4 级提示、结构变式与确定性评分
│   ├── storage.py               # 9 张核心 SQLite 表读写、Beta 掌握度与复习队列
│   ├── phase2_api.py            # 会话、诊断、提示、复测、轨迹、掌握度路由
│   ├── phase3_api.py            # 分位数计算与概率实验室（Bayes/三门/CI/后验密度）路由
│   ├── phase5_api.py            # 题干改字仪、检验功效曲线与分布实验路由
│   ├── stats_api.py             # 统计决策罗盘与 CSV 前提体检路由
│   ├── practice.py              # 15 分钟靶向微测抽题、草稿与确定性评分
│   ├── exam.py                  # 70 分深圳模拟卷接口与 _score 评分函数
│   ├── exam_questions.py        # 基于深圳卷蓝图的参数化 17 题生成器
│   ├── exam_pdf.py              # 仿哈工大（深圳）真实考卷与参考答案 A4 HTML/PDF
│   ├── exam_timer.py            # 独立 assessment_timers 表与暂停/恢复 SQLite 触发器
│   ├── handwritten_exam.py      # 手写多图/PDF 拆页、视觉转写、核对与重批事务
│   ├── mistakes.py              # 错题本 CRUD、三来源同步与 A4 复盘手册导出
│   ├── pitfalls.py              # 个人易错卡 CRUD 与章节预归类
│   ├── problem_ocr.py           # 题干/推导/易错卡/错题四类图片 OCR 与脱敏
│   ├── chapter_classifier.py    # 第 1–9 章规则优先 + 模型兜底归类器
│   ├── pdf_export.py            # Edge Headless + KaTeX + PyMuPDF A4 矢量生成内核
│   └── tools/                   # symbolic_audit, dual_verify, mastery, labs, flipper, stats_compass, csv_statistics, textbook
├── frontend/src/                # React 19 + TS 前端工作台
│   ├── main.tsx                 # 三栏外壳、主题记忆、分隔拖拽、导航徽标（含「已暂停」）
│   ├── MathText.tsx & math-format.js  # 前后端共享的 KaTeX + 手输公式解析器
│   ├── DiagnosisPanel.tsx       # 错题诊断、原书跳转、4 级提示、双校验与无提示复测
│   ├── NotebookPanel.tsx        # 错题本、三来源协同、筛选与 A4 复盘手册导出
│   ├── PitfallsPanel.tsx & FlipperPanel.tsx & ChapterPicker.tsx # 易错点专题与自动归章
│   ├── PracticePanel.tsx & HandwrittenExam.tsx # 微测、模拟卷、暂停计时与手写批改工作流
│   ├── ToolsPanel.tsx & CompassPanel.tsx       # 分位数、实验室、统计罗盘、CSV 体检与看板
│   └── studentText.ts           # 展示层术语学生友好化映射（保持后端封存源码不变）
├── data/
│   ├── textbook/toc.json        # 第 0–9 章 + 附录 142 条已核对目录（+12 偏移）
│   ├── textbook/items.json      # verified: true 教材条目索引
│   └── exams/shenzhen_blueprint.json # 6 套深圳校区往年真题结构蓝图
├── eval/
│   ├── dev_cases/               # 10 例开发回归集
│   ├── hit_probbench/           # 已封存 36 题评测集、4 组对照日志与 seal.json 指纹
│   └── diagnosis_holdout_20261202/ # 24 份第 1–8 章新题盲测集与三版对照报告
├── docs/                        # DESIGN.md, REVIEW.md, USER_GUIDE.md, VIDEO_GUIDE.md, DEV_DOC.md, screenshots/
├── scripts/                     # 验收脚本、Phase 7 基准校验、start_dev.ps1 启动脚本
└── tests/                       # 216 项 Python 单元测试 + tests/test_math_format.mjs
```

> **只读原始资料约定**：项目根目录的原版教材 PDF、同步训练 PDF、真题 zip 与本地临时测试截图 `*.jpg` 均被 `.gitignore` 排除，代码严禁修改或提交；测试数据库、`data/cache/`、`data/raw/` 与 `.env` 均不入库。

---

## 4. 核心子系统实现说明

### 4.1 逐行符号审计、开放题扩展审计与双校验引擎
- **`backend/tools/symbolic_audit.py`**：通过受限解析流程处理推导步骤中的代数算式，逐行识别最先违反数学等价或前提约束的位置（如条件概率方向倒置、方差未知误用 $Z$、平方变换漏负分支、未假设独立/不相关即拆分期望或方差）。
- **`backend/extended_audit.py` & `backend/extended_diagnosis.py`**：在不改动封存文件的前提下，通过 `phase2_router` 之前挂载的 `POST /api/sessions/{session_id}/diagnoses` 包装入口对开放题 `unverified` 行执行两层增强审计：
  1. **第一层（确定性扩展规则）**：剥离中文引导词、拆解连等式/不等式链、检查绝对值竖线配对，从题干用 `SymPy Rational` 精确计算派生 `Cov(X,Y)=E(XY)-E(X)E(Y)` 与 $E(X^2)$，覆盖线性期望 `E(aX+bY+c)`、线性组合方差（漏协方差、漏平方、符号错等 5 类）及切比雪夫上界等第 1–8 章常见公式错误。
  2. **第二层（`OpenAuditor + DefenseVerifier` 双阶段逻辑复核）**：开启推理模型（保留 `reasoning_content` 多轮续接）并挂载 `math_sandbox` 验算工具（分别限 5 轮和 3 轮）。初审提出 `red` 后由独立 `DefenseVerifier` 尝试为正确另解辩护并回溯更早根因；结合代码数字白名单（含题设、学生原行与成功工具返回值）、LaTeX/Unicode 统一归一化与防等价误报闸门，24 题新题盲测（[report.md](../eval/diagnosis_holdout_20261202/report.md)）在线首错命中由 `0/16` 提升至 `10/16`（另有 3 题安全降级黄标提示，8 份正确另解保持 `0/8` 误报）。
- **`backend/math_sandbox.py`**：AST 白名单驱动的受限计算沙箱（零 `exec`/`eval`），提供 `evaluate_math` 与 `compare_math`，支持符号微积分、级数、组合与 `SciPy` 分布/分位数；采用常驻隔离子进程逐行 JSON 通信（首启限时 15s、单次 4s 超时强杀自愈，Windows 暖态中位耗时 15 ms）。
- **`backend/tools/dual_verify.py`**：对每个重点病例给出确定性解析值，同时运行默认 `N = 50,000` 次蒙特卡洛抽样计算 Wilson 95% 波动区间与有效样本量 `n_eff`；当区宽大于门限 `0.04`（多见于稀有事件）时标记有效样本不足并估算所需试验规模，防止盲目迷信小样本模拟。

### 4.2 零侵入扩展与 Phase 7 封存保护
`eval/hit_probbench/seal.json` 对以下核心评测关联文件记录了 SHA-256 指纹：`backend/agents.py`、`backend/llm.py`、`backend/phase2_api.py`、`backend/storage.py`、`backend/teaching.py`、`backend/tools/dual_verify.py`、`backend/tools/symbolic_audit.py`、`backend/tools/textbook.py`、`data/exams/shenzhen_blueprint.json`、`data/textbook/items.json`、`data/textbook/toc.json`、`eval/dev_cases/dev_cases.json` 及评测集脚本。

为在不破坏已封存基准的前提下迭代新功能，后续全部模块采取**零侵入隔离设计**：
- **错题本**：`backend/mistakes.py` 独立建表 `mistakes`，通过只读查询 `diagnoses` / `attempts` / `practice_quizzes` / `practice_exams` 自动幂等同步错题，利用 `deleted = 1` 软删除防止被删错题重复自动收录。
- **灵活计时与暂停**：`backend/exam_timer.py` 在独立表 `assessment_timers` 保存自定义时长、不限时标记与冻结剩余秒数，并通过 SQLite 触发器（`finish_exam_timer` / `finish_quiz_timer`、`block_exam_draft_while_paused` / `block_quiz_draft_while_paused`）与 `storage.py` 协同——暂停时顺延主表 `deadline_at` 防止封存代码误判超时，交卷更新状态时在同一个 SQLite 事务内自动收敛暂停累计时长。
- **展示层术语替换**：`frontend/src/studentText.ts` 仅在前端渲染阶段将偏评测学术化的内部术语映射为本科生易懂表达，避免触动封存后端字符串。

### 4.3 离线矢量 A4 PDF 排版引擎（`pdf_export.py`）
1. 前后端共用同一套公式分词逻辑 `frontend/src/math-format.js`（纯数字/百分数保留正文 `tabular-nums` 无衬线体，显式 `$...$` 与数学变量/表达式走 KaTeX；前端 `.math-inline` 使用 `display: inline; overflow: visible` 确保中文、字母、数字严格同一水平基线）。
2. `pdf_export.html_document()` 内嵌本地 `katex.min.css`（base64 内联全部 `woff2` 字体）、`katex.min.js`、`math-format.js`，配置带随机 `nonce` 的 CSP 策略，所有用户输入经 `html.escape()` 转义。
3. 通过 Edge/Chrome Headless `--print-to-pdf` 输出标准 A4 纵向（`595.28 × 841.89 pt`），并在确认 `NOT_READY_MARK` 消失且页边距合规后，使用 `PyMuPDF` 的内置 `china-s` 字体在每页固定边距绘制中文页眉与 `第 X 页 / 共 Y 页` 页码。当运行环境找不到 Chromium 时返回 HTTP 503，前端自动引导至同版式 **「打开 A4 打印预览」** HTML 页面兜底。

### 4.4 视觉 OCR 与章节自动归类（`problem_ocr.py`、`chapter_classifier.py`）
- **四类 OCR 端点**：`/api/tools/ocr-problem`、`/api/tools/ocr-derivation`、`/api/tools/ocr-pitfall`、`/api/tools/ocr-mistake`，统一共享 `DiagnosisInput` 图片格式（PNG/JPEG 文件头 magic bytes 校验与约 2 MB 限制）及密钥脱敏 `redact()`；推导识图系统提示明确禁止模型替学生纠错。
- **双层归类器（`classify_chapter`）**：先结合 `data/textbook/toc.json` 第 1–9 章小节标题、`items.json` 已核对术语以及权重词表做本地规则打分；仅当无唯一高分命中且 `.env` 模型可用时发起轻量语义分类兜底。

### 4.5 深圳模拟卷生成与手写答卷重批闭环
- **`backend/exam_questions.py`**：根据 `seed` 确定性生成 5 填空 + 5 选择 + 7 解答（70 分），题干内置计算所需分位数并通过 `SymPy` / `SciPy` 解析求值。
- **`backend/handwritten_exam.py`**：支持最多 12 张 PNG/JPEG（单张 ≤ 6 MiB、总量 ≤ 20 MiB）或 1 份 ≤ 12 页手写 PDF；使用 `PyMuPDF` 逐页渲染并通过信号提示词向视觉模型提供公开题号与步骤 ID（绝不传参考答案）。用户核对修正后提交确定性 `_score` 评分；支持纠正识图数字后重新批改，由 `_replace_attempts` 在 `BEGIN IMMEDIATE` 事务中原子替换原作答并重算对应 `knowledge_id` 的无提示 Beta 掌握度。

---

## 5. 核心后端 API 路由一览

| 模块 | 前缀 / 路由 | 方法 | 主要职责 |
|---|---|---|---|
| **基础与原书** | `/api/health`、`/api/runtime`、`/api/textbook/toc`、`/api/textbook/pages/{pdf_page}`、`/api/practice/blueprint` | `GET` | 健康检查、模型就绪状态、原书目录、144 DPI 扫描页缓存、深圳卷蓝图 |
| **诊断与复测** | `/api/sessions`、`/api/sessions/{sid}/diagnoses`、`/hints`、`/attempts`、`/trace` | `GET/POST/PATCH` | 会话切换、逐行审计、4 级提示、无提示复测与防剧透轨迹 |
| **掌握度与原书条目** | `/api/mastery`、`/api/mastery/{id}`、`/api/mastery/{id}/density`、`/api/calibration`、`/api/review-queue`、`/api/textbook/items` | `GET` | Beta 掌握度与密度曲线、Brier 校准、到期复习队列、已核对条目搜索 |
| **错题本** | `/api/mistakes`、`/{id}`、`/sync-diagnoses`、`/from-assessment`、`/export/pdf` | `GET/POST/PATCH/DELETE` | 三来源汇聚、多条件筛选、软删除管理、导出 A4 复盘手册 PDF |
| **易错点专题** | `/api/pitfalls`、`/{id}`、`/classify` | `GET/POST/PATCH/DELETE` | 个人易错卡 CRUD 与规则/模型章别预归类 |
| **图片 OCR** | `/api/tools/ocr-problem`、`/ocr-derivation`、`/ocr-pitfall`、`/ocr-mistake` | `POST` | 题干、逐行推导、易错卡与错题图片转写 |
| **微测与模拟卷** | `/api/practice/quizzes/*`、`/api/practice/exams/*`（含 `/pause`、`/resume`、`/abort`、`/submit`、`/export`） | `GET/POST/PATCH` | 靶向微测、70 分深圳卷制卷、草稿、灵活计时暂停/继续、提前结束（不评分）与评分 |
| **考卷 PDF 与手写批改** | `/api/practice/exams/{id}/paper.pdf`、`/answer.pdf`、`/handwritten`、`/mode`、`/inspect`、`/transcribe`、`/grade` | `GET/PUT/POST` | 空白 A4 试卷与防剧透 A4 答案导出；手写 PDF 拆页、转写与重批 |
| **拓展实验室与体检** | `/api/tools/quantile`、`/tools/flipper`、`/tools/compass`、`/tools/csv-check`、`/labs/bayes`、`/monty-hall`、`/ci-coverage`、`/power`、`/distribution` | `POST` | 分位数、条件改字、统计罗盘、CSV 前提体检与 4 组交互实验 |

---

## 6. SQLite 数据库结构（`data/app.db`）

- **主表（`backend/storage.py`，9 张）**：
  - `sessions`、`messages`、`traces`：保存学习会话、对话记录与多/单 Agent 运行轨迹。
  - `diagnoses`、`hint_progress`：保存诊断完整结果（JSON）与提示展开层级（0–4）。
  - `attempts`、`mastery`：保存无提示作答、把握程度、错因及知识点 Beta 后验 `(alpha, beta)`。
  - `practice_quizzes`、`practice_exams`：保存靶向微测与 70 分模拟卷题目快照、草稿、截止时间与批改结果。
- **扩展表（独立模块管理，4 张）**：
  - `mistakes`（`backend/mistakes.py`）：错题本主表，以 `(source_type, source_key)` 唯一约束去重，含 `deleted` 软删除标识与 `mastered`、`confidence` 等筛选列。
  - `user_pitfalls`（`backend/pitfalls.py`）：个人补充易错卡（标题、章节、错例、正解、提醒与可选参考 PDF 页）。
  - `assessment_timers`（`backend/exam_timer.py`）：微测与模拟卷自定义时长、不限时、暂停时间及冻结秒数。
  - `exam_handwritten_submissions`（`backend/handwritten_exam.py`）：纸笔作答开关、视觉原始转写、核对后修改及订正版本号。

---

## 7. 测试、封存验证与构建流程

在项目根目录执行以下全套验证命令（测试均使用隔离临时数据库，不触碰 `data/app.db`）：

```powershell
# 1. 验证 Phase 7 封存基准完整性（36 题、144 条记录、文件哈希一致）
.\.venv\Scripts\python.exe scripts/check_phase7.py

# 2. 运行后端全量单元测试（当前 216 项，含扩展审计、沙箱并发与 A4 PDF/计时测试）
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_*.py

# 3. 运行新题盲测统计评分与前端测试/生产构建
.\.venv\Scripts\python.exe eval/diagnosis_holdout_20261202/run.py score --tag logic_review_v2
node --test tests/test_math_format.mjs
npm.cmd --prefix frontend run build
```

---

## 8. 安全边界与后续演进路线

1. **安全规范**：`.env` 密钥只在服务端读取，异常信息返回前统一经过 `agents.redact()` 脱敏；PDF 构造与 CSV 解析均有字节与嵌套上限校验；A4 参考答案接口严格校验提交状态防止提前泄露。
2. **后续演进（多端共享与自带 Key）**：当前版本聚焦单机本地高可靠教学闭环。后续面向全班或跨设备试用，规划采用「邀请码注册（`data/auth.db`）+ 按用户拆库隔离（`data/users/<id>.db`）+ 用户自带任意 OpenAI 兼容 API Key（BYOK，加密落库 + SSRF 校验）+ 前端拍照自动压缩转 JPEG + 单端口托管前端静态产物」演进方案，无需改写现有封存审计与评测内核即可平滑升级。
