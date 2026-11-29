# HIT 概率论学习工作台

哈工大（深圳）《概率论与数理统计》课程大作业。三栏工作台支持错题逐行诊断、原书跳页、分级提示、错步联动实验、独立复测和 15 分钟靶向微测。

## 安装

在项目根目录打开 PowerShell。使用 Python 3.14、Node.js 24 和 npm。教材原始 PDF 放在项目根目录，文件名为 `[HIT教材]概率论与数理统计第三版.pdf`。

首次安装可使用 uv。

```powershell
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe -r backend/requirements.txt
npm.cmd --prefix frontend ci
```

也可以用 Python 自带的 venv 和 pip 安装后端。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

## 启动

在项目根目录用 PowerShell 启动日常工作台。脚本等待前后端就绪，并输出浏览器地址和日志目录。

```powershell
.\scripts\start_dev.ps1
```

[工作台](http://127.0.0.1:5173/) 使用后端端口 8000。学习记录保存在 `data/app.db`。

手动启动时，在两个终端分别运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd --prefix frontend run dev
```

浏览器打开 [HIT 概率论工作台](http://127.0.0.1:5173/)。左侧目录的数字是印刷页码，阅读器输入框接受从 1 开始的 PDF 页序。输入 46 可以看到印刷 P.34 的例 2.3.2。第一次打开某页时，后端生成 144 DPI PNG，保存在 `data/cache/`。

使用模型时，将 `.env.example` 复制为 `.env`，在本机填写 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL`。后端启动时读取配置，修改后需重启后端。配置缺失时工作台显示填写提示，教材、预置题的规则审计和本地计算工具仍可使用。图片识别和开放题的自然语言转写需要模型。

## 使用工作台

桌面可拖动两条分栏线。键盘聚焦分栏线后，用方向键微调，按住 `Shift` 移动更大步长，双击恢复默认栏宽。顶栏可收起左栏或切换深浅主题。栏宽、收起状态和主题会保留，字体文件由项目本地提供。窄屏采用纵向布局。

在「错题诊断」新建或切换会话，或从输入区的「填入示例」选择预置题。题目、推导可分别上传、拖入或用 `Ctrl+V` 粘贴 PNG／JPEG。配置视觉模型后，识别结果直接显示为公式排版。点「编辑原文本」可核对和修改数值、公式及 `[无法辨认]` 处，再点「完成编辑看排版」。推导识别保留原来的变形步骤。提交后可查看首错、点击原书依据跳页、逐级查看提示，并提交带把握程度的独立复测。

右栏常驻原书阅读器和分位数计算器。原书支持 85%、100%、118%、适应宽度和护眼柔光。计算器提供 Z、t、χ²、F 分位数和累计概率。双侧尾部概率指两侧合计，两端各占一半。

「易错点专题」收录五组教材辨析和四组题干改字对照。点题干中的条件词可对比公式和结果，并继续查看实验或开始复测。「我的补充」支持手动填写，也可导入识图结果后编辑、按章节筛选和删除。可附 PDF 页序，卡片保存到本地 SQLite。新增易错点或错题时默认按知识点自动匹配章节，可点「智能归类」预览，也可手动指定章节或选择「不归章」。

「错题本」会自动收录诊断发现的错步、缺失的假设和失败的变式复测。微测或模拟卷交卷后，可按题加入或取消收录。也可手动新增，或上传、拖入、粘贴错题截图并核对识别结果。支持按章节、到期和高把握错题筛选，标记掌握状态，编辑提醒，跳转已核对的教材依据，或返回同考点复测。「导出 A4 复盘手册 PDF」使用当前筛选范围。

在「练习与模拟卷」选择 3 或 4 道微测题。微测默认 15 分钟，可选预设、输入 5–120 分钟或不限时。限时卷可暂停和继续，刷新时从后端恢复冻结的剩余时间和已保存的草稿。暂停时可切换板块、查看教材与工具，作答区仍锁定。点击左栏带「已暂停」的练习入口可返回，继续计时或直接交卷。每题选择把握程度，交卷后查看分步得分、原书证据和历次成绩。这里也可查看六套深圳卷的只读蓝图。

「70 分深圳模拟卷」默认 120 分钟，可选预设、输入 15–360 分钟或不限时。在线和纸笔模式都支持暂停和继续。试卷含 5 道填空、5 道选择和 7 道解答。填写种子可复现题目。开考即可下载空白 A4 试卷，PDF 和 Markdown 按所选时长标注。交卷后可下载 A4 参考答案，查看分步评分和按章、按错因汇总的失分。试卷按往年深圳卷题型与分值结构生成，非押题预测。

纸笔作答后可上传最多 12 张 PNG／JPEG，或一份不超过 12 页的 PDF。图片单张最大 6 MiB，整份答卷最大 20 MiB。可调整识别顺序或移除误传页。识别经本机 `.env` 配置的视觉模型完成。核对公式、各步待评答案和把握度后点击「确认并批改」。发现数字或选项识别错时可修正并重新批改，学习记录按同一次作答更新。纸笔模式到时仍可上传。

A4 PDF 由本机 Edge 或 Chrome 和本地 KaTeX 资源生成。若后端找不到浏览器，可从对应的「打开 A4 打印预览」进入同版式页面，用浏览器打印或另存为 PDF。

网页与 PDF 共用公式识别。正文中的页码、普通数字和百分数使用正文数字样式。明确写成 `$...$` 的内容仍按数学公式排版。

「拓展」包含概率实验室、统计罗盘与 CSV 体检、学习诊断看板。可从诊断错步直接打开带原题参数和错解公式的实验。滑块由后端重新计算，图表随主题切换。独立复测与可判分的无提示作答会更新掌握度估计、把握程度校准和复习队列。

「CSV 前提体检」可粘贴或上传 UTF-8 CSV，最多 1 MB、5,000 行观测。单样本用一列，独立或配对样本用两列。两独立样本长度不同时，较短组只在列末留空并保留分隔逗号。选择列标题和样本设计后运行体检，也可先试用合成样例。配对关系和方差已知等条件来自抽样设计或题设。小样本明显偏态时，面板会标明教材公式的限制，并给出适用的对照方法。

## 验收

两端启动后，在项目根目录运行。

```powershell
.\.venv\Scripts\python.exe scripts/check_phase1.py --base-url http://127.0.0.1:5173
npm.cmd --prefix frontend run build
```

脚本检查健康接口、8 个独立读图核对过的目录跳转，并将抽查的 API 图片与原书对应页的直接渲染结果比较。首尾页和两个越界页也在检查范围内。

### Phase 2

```powershell
.\.venv\Scripts\python.exe -m scripts.check_llm
.\.venv\Scripts\python.exe -m scripts.check_phase2
```

模型探测按文本、函数调用与回传、PDF 第 46 页局部图像的顺序运行。验收脚本先跑单测和两种编排的本地回归。有可用的 `.env` 时，继续运行两种真实模型模式及独立复标。可加 `--offline` 跳过模型调用。报告默认写到 `data/cache/phase2_report.json`，测试使用临时 SQLite 数据库。

### Phase 3

```powershell
.\.venv\Scripts\python.exe scripts/check_phase3.py --base-url http://127.0.0.1:5173
npm.cmd --prefix frontend run build
```

脚本检查分位数和小尾概率、三门规则的条件胜率、报警复用反事实、置信区间构造和样本方差偏差。指定 `--base-url` 后，还会检查运行中的计算接口。

### Phase 4

```powershell
.\.venv\Scripts\python.exe scripts/check_phase4.py --base-url http://127.0.0.1:5173
```

Phase 4 检查微测选题、15 分钟截止、判分事务和六卷蓝图分值。真题页图、原始解压件和模型提取缓存放在忽略目录。归纳结果在 `data/exams/shenzhen_blueprint.json`。

### Phase 5

```powershell
.\.venv\Scripts\python.exe scripts/check_phase5.py --base-url http://127.0.0.1:5173
.\.venv\Scripts\python.exe -m unittest discover -s tests
npm.cmd --prefix frontend run build
```

Phase 5 检查单工作台配置、链 3/4 教材条目、审计与复测、功效实验、改字仪四组对照和蓝图归章。这组测试不调用模型。

### Phase 6

```powershell
.\.venv\Scripts\python.exe scripts/check_phase6.py --base-url http://127.0.0.1:5173
.\.venv\Scripts\python.exe -m unittest discover -s tests
npm.cmd --prefix frontend run build
```

验收覆盖模拟卷结构与复算、草稿恢复、分步判分与学习记录回写、试卷导出，以及统计罗盘和 CSV 输入边界。测试答卷写入临时 SQLite 库。指定 `--base-url` 时也会探测运行中的计算和历史接口。

### Phase 7

```powershell
.\.venv\Scripts\python.exe scripts/check_phase7.py
.\.venv\Scripts\python.exe scripts/smoke_workbench.py --base-url http://127.0.0.1:5173
```

HIT-ProbBench 的 36 道题、独立复标、封存指纹和逐题记录位于 `eval/hit_probbench/`。`check_phase7.py` 独立重生成参考数值，检查四组各 36 条记录，并复算 `summary.json`。`--inputs-only` 只检查题集和本地测试。冒烟脚本用临时 SQLite 验证会话、复测和答卷。

四组实跑已完成，共 144 条记录。综合正确分别为 26、26、31 和 30 题。分题型结果、引用核实、调用数、耗时及 token 见 [summary.json](eval/hit_probbench/summary.json)。分歧题和随机抽查题见 [REVIEW.md](docs/REVIEW.md#phase-7-评测集人工复核)。

如需恢复中断的实跑，保持封存文件不变并运行 `scripts/run_benchmark.py`。脚本读取本地 `.env`，只发起还未完成的组别和题目，产出原始 JSONL 和汇总。运行前先检查封存指纹。模型答复格式错误纳入失败题，传输失败保留作续跑。

## 接口

后端启动后可查看 [OpenAPI 交互文档](http://127.0.0.1:8000/docs)。Vite 开发页面通过同源 `/api` 访问。

| 接口 | 用途 |
|---|---|
| `GET /api/textbook/items`、`GET /api/textbook/items/{item_id}` | 只查询已核对的教材条目。列表支持 `q`、`error_code`、`chain` |
| `POST /api/sessions`、`GET /api/sessions`、`GET /api/sessions/{id}` | 创建和查询会话。默认 `mode: "multi"`，对照模式为 `"single"` |
| `POST /api/sessions/{id}/diagnoses` | 提交 `problem` 及 `derivation` 或 `steps`，可带 `image_data_url`。单次可覆盖 `mode`。返回 `run_id`、审计、证据、校验摘要和变式字段 |
| `POST /api/tools/ocr-problem` | 接收 PNG／JPEG 的 `image_data_url`，返回可编辑的题干 `text` 及来源 `model_image` |
| `GET /api/sessions/{id}/diagnoses/{run_id}`、`POST /api/sessions/{id}/diagnoses/{run_id}/hints` | 读取诊断并逐级展开原题提示，第 4 级提供数值解析 |
| `POST /api/sessions/{id}/diagnoses/{run_id}/attempts` | 提交变式 `answers`、把握程度 `confidence`（0.6、0.8、0.95）和可选的 `used_hint`。重复提交返回同一条已记录作答 |
| `GET /api/sessions/{id}/trace?run_id=…` | 查询运行轨迹，含角色、模式、工具、耗时、token 和修订依据。原题答案随第 4 级提示揭示 |
| `GET /api/mastery`、`GET /api/mastery/{knowledge_id}`、`GET /api/calibration`、`GET /api/review-queue` | 查看无提示复测积累的掌握度、校准与复习顺序 |
| `PATCH /api/sessions/{id}` | 保存当前会话使用的 Agent 模式 |
| `POST /api/tools/quantile` | 计算临界值、累计概率和上尾概率 |
| `POST /api/labs/bayes`、`POST /api/labs/monty-hall`、`POST /api/labs/ci-coverage` | 返回实验数值与图表数据 |
| `GET /api/mastery/{knowledge_id}/density` | 返回 Beta 后验密度曲线 |
| `GET /api/runtime` | 查询本地模型设置是否已填写 |
| `POST /api/tools/flipper`、`POST /api/labs/power`、`POST /api/labs/distribution` | 计算改字对照、检验功效或关联函数分布模拟 |
| `GET/POST /api/practice/quizzes`、`GET/PATCH /api/practice/quizzes/{id}`、`POST /api/practice/quizzes/{id}/submit` | 读历史、开卷、保存草稿、交卷 |
| `GET /api/practice/blueprint` | 读取深圳卷结构、章节分值和考法汇总 |
| `GET/POST /api/practice/exams`、`GET/PATCH /api/practice/exams/{id}`、`POST /api/practice/exams/{id}/submit` | 读取模拟历史、按种子开卷、保存草稿和交卷 |
| `GET /api/practice/exams/{id}/export` | 下载已结算试卷和分步解析 |
| `POST /api/tools/compass`、`POST /api/tools/csv-check` | 定位统计方法，执行本地 CSV 前提检查与推断 |

数值求解支持四条错因链的预置案例。可用 `case` 显式选择案例，用 `parameters` 提供相应数值。题干与原书例 2.3.2、7.2.1、7.2.2 相符时可以使用教材数据。改写参数或条件后，条件不足时返回诊断与澄清问题。手写图识别及复杂表达式转写会标明模型来源。可直接解析的原式由程序优先判定。
