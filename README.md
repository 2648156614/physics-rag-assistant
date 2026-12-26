# 大学物理课程知识库 AI 助教（原生 RAG 后端）

面向大学物理课程的本地化 RAG 问答助教系统，支持多份 PDF 课件解析、本地中文向量检索、混合召回排序、物理页码溯源、SSE 流式输出与域外问题阈值拒答。

## 核心架构与特性

- **文档解析与语义边界分片**（`vector_store.py`）：基于 `pypdf` 提取 PDF 物理页码文本，按 `400` 字滑动窗口 + `50` 字重叠切分，优先在句号/分号/换行符断句，并校验 Tokenizer 长度上限（`<= 450 token`）。
- **本地中文向量模型 + 两级缓存**：内置 `BAAI/bge-small-zh-v1.5` 本地 CPU 推理（无 Embedding API 费用）；基于文档内容 SHA-256 指纹实现**内存 + `.npz` 压缩磁盘两级缓存**，通过临时文件原子替换与线程锁（`RLock`）保证并发安全。
- **双路混合检索 + RRF 融合 + 阈值拒答**：结合稠密向量余弦相似度检索与词法双字切片关键词检索，采用 **RRF（倒数排名融合）** 排序；支持短追问（`<16` 字）自动拼接上一轮对话上下文；通过可配置相似度阈值（默认 `VECTOR_MIN_SIMILARITY=0.53`）拦截域外问题，减少模型幻觉。
- **SSE 流式转发与防注入约束**（`server.py`）：原生实现 `text/event-stream` 流式代理，先推来源页码（`sources`）再逐块推正文，处理截断告警与客户端断连；Prompt 强制物理页码溯源与无依据拒答。

## 快速启动（Windows PowerShell）

```powershell
cd D:\zhujiao\physics-demo-20261009
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$env:MODEL_API_KEY  = "替换为你的API密钥"
$env:MODEL_BASE_URL = "https://api.deepseek.com/v1"
$env:MODEL_NAME     = "deepseek-chat"
.\.venv\Scripts\python.exe server.py
```

启动后浏览器访问 `http://127.0.0.1:8056`，上传课程 PDF 即可体验流式问答与页码溯源。详细部署说明见 [LOCAL_VECTOR_SETUP.md](LOCAL_VECTOR_SETUP.md)。

## 离线检索评测结果

基于 4 份大学物理真实课件（`0 矢量相关运算`、`1-1 质点运动的描述`、`1-2 圆周运动`、`1-3 相对运动`，共 `127` 个分片）和 20 道测试题（15 道域内物理题 + 5 道域外拒答题），运行 `.\.venv\Scripts\python.exe eval_retrieval.py` 实测结果如下：

| 指标 | 纯词法检索 | 混合 RRF（阈值 0.45） | 混合 RRF（校准阈值 0.53） |
| :--- | :---: | :---: | :---: |
| 域内 Top-5 命中率（15 题） | 93.3% (14/15) | 100.0% (15/15) | **100.0% (15/15)** |
| 域外问题拒答拦截率（5 题） | - | 20.0% (1/5) | **100.0% (5/5)** |
| 缓存加载 / 单次检索耗时 | - | 19.7 ms / 12.0 ms | **~20 ms / ~12 ms** |

> 阈值校准依据：实测域内问题最高余弦相似度区间为 `[0.543, 0.744]`，域外问题为 `[0.443, 0.526]`，因此默认阈值校准为 `0.53`（可通过环境变量 `VECTOR_MIN_SIMILARITY` 动态调整）。

## P1 后端工程化

本次不引入新依赖、不切换 Agent 框架、不改变现有 UI 样式。`index_document` 的三元组返回值、`retrieve_vectors` 签名和评估脚本保持兼容。检索排序抽到同一内部函数；默认阈值及原有规则保持不变：原始余弦相似度 `>=0.53`，或词法重合度 `>=0.4` 且余弦相似度 `>=0.43`。RRF 分数不用于相似度阈值过滤。

### 文档 ID 与兼容接口

- `POST /api/pdf` 返回原有 `name/pages/emptyPages/vectorChunks/vectorCached`，新增 SHA-256 `docId`。
- 前端保留上传结果，聊天只发送 `docIds`，不重复发送课件正文。刷新页面后仍需重新上传；部署本次更新后请强制刷新浏览器。
- `POST /api/chat` 请求示例：

```json
{"docIds":["上传接口返回的64位十六进制指纹"],"question":"什么是向心加速度？","history":[],"language":"zh","preference":"先解释概念","stream":true}
```

- 显式 `docIds` 必须为非空字符串列表，每项严格64位十六进制；支持大写并归一化小写，去重排序。非法格式400，不存在404，绝不回退旧 `documents`。未提供 `docIds` 时仍兼容旧版完整 `documents`。
- `get_document_id(document)` 暴露原有指纹；`load_by_doc_id` 优先内存，其次只读磁盘 `.npz`，不会创建或重建索引。缺失提示“课件索引已失效，请重新上传 PDF”；损坏返回503并提示重新上传，不静默重建。
- 答案缓存命中前同样校验所有文档存在性。进程内存中尚有索引时，磁盘删除不使其失效；内存和磁盘均不存在时404。

### 答案缓存、限流与重试

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `ANSWER_CACHE_TTL` | `3600` | 答案缓存有效期，秒；不大于0时禁用写入 |
| `ANSWER_CACHE_SIZE` | `200` | LRU最大条数；不大于0时禁用写入 |
| `RATE_LIMIT_PER_MIN` | `15` | 每IP 60秒滑动窗口配额；0关闭 |
| `UPSTREAM_RETRY_BACKOFF` | `1` | 重试基准秒数，依次等待该值和两倍该值 |

缓存和限流配置在启动时读取，修改后需重启服务；重试间隔在每次调用时读取。

仅 `history` 为空且有 `docIds` 的首轮问题可命中/写入答案缓存。Key覆盖排序后的文档ID、语言、实际发送的偏好、问题（Unicode NFC及空白归一化）、模型名称、接口基础地址、提示词版本和内容，不包含密钥。提示词内容改变会自动隔离缓存，流程语义改变时还应更新 `PROMPT_VERSION`。缓存为进程内存级，重启清空，无并发同问题合并机制。

流式命中按 `sources → delta(cached:true) → done(cached:true)` 返回；非流式返回 `answer/sources/cached:true`。命中不检索、不调用上游，但仍占用限流配额。域外拒答、空答案、缺少结束原因、过滤结果、`length`截断和中途异常均不缓存。流式必须同时收到 `finish_reason:stop` 和 `[DONE]` 才写入；非流式必须 `finish_reason:stop` 且答案非空。

以 `client_address[0]` 限流，不信任客户端提供的转发IP。超限HTTP 429，正文 `{"error":"请求过于频繁，请稍后再试。"}`。当前是本机单进程演示，代理部署时需要另行设计可信代理与共享限流。

流式、非流式统一由 `open_upstream` 建立连接：仅网络 `URLError/TimeoutError` 和HTTP `429/502/503/504` 重试，最多两次（共三次尝试）；`400/401/403` 等立即失败。重试耗尽或鉴权失败向前端返回502。重试只发生在向浏览器发送流式响应头之前；开始输出后中断，以SSE `error` 告知，保留已有内容，绝不重放拼接。

### GET /api/stats

返回当前进程的累计统计，不持久化，重启清零；不返回密钥或用户原文。

| 字段 | 口径 |
| --- | --- |
| `total_requests` | 通过参数校验的 `/api/chat` 数，含缓存命中、404、429、配置503及上游失败；参数400、上传和GET请求不计 |
| `cache_hits` / `cache_hit_rate` | 缓存命中数 / 命中数除以总请求数；比率保留4位小数，零请求为0 |
| `ood_blocked` | 实际检索结果为空、触发拒答次数 |
| `rate_limited` | 限流429次数 |
| `upstream_errors` | 一次逻辑上游调用最终失败的次数，不按重试次数累加；包括异常响应、无正常结束原因、流中断；正常返回的长度截断单独警告，不计错误 |
| `avg_retrieve_ms` | 实际检索耗时均值（毫秒），包含失败的检索尝试；缓存命中和检索前失败不参与 |
| `avg_ttft_ms` | 从参数校验通过，到首个非空回答片段发出，仅计非缓存且正常完整输出；包含检索/重试等待。非流式只能在完整回答到达时测量，作为近似值 |
| `total_prompt_tokens` | 上游返回的输入token；缺少时按实际发送的全部消息正文字符数 `max(1,len(text)//2)` 估算 |
| `total_completion_tokens` | 上游返回的输出token；缺少时按实际收到的回答字符数单独估算 |
| `token_usage_estimated` | 至少一个token字段使用估算的上游响应次数，不是token数量 |

流式请求附带 `stream_options:{"include_usage":true}`。上游未返回usage时兜底估算，部分响应有真实字段时保留真实字段；中断后的已接收内容也参与估算。缓存命中、拒答以及未建立上游响应的失败不累计token。思考token等厂商口径差异、重试前服务端实际发生但未报告的消耗无法准确估算，因此本统计不能代替账单。若服务商不支持 `stream_options`，其400会直接报告而不重试，应按该服务商文档调整接口适配。

### 自动化验收

```powershell
cd D:\zhujiao\physics-demo-20261009
.\.venv\Scripts\python.exe -m unittest test_api_p1.py -v
.\.venv\Scripts\python.exe eval_retrieval.py
```

已下载完整模型时，可在运行检索评估前设置离线模式，避免不必要的联网检查：

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
```

接口测试使用标准库unittest、端口0的本机 `ThreadingHTTPServer`、Mock上游及向量检索，不使用真实API额度或真实模型。磁盘加载测试只写系统临时目录，不写项目 `vector_data/`、`model_cache/` 或 `.venv/`；必须允许本机回环连接与临时目录读写，受限沙箱需在授权环境中执行。测试覆盖ID校验/404/磁盘只读加载、旧版兼容、JSON及SSE缓存、TTL/LRU、多轮不缓存、限流、退避重试、截断/断流不缓存、token与统计。

P1实施前基线：4份课件、127片段，阈值0.53；域内混合Top-5 **15/15**，域外拦截 **5/5**。该20题回归集用于防退化，不代表全部问题均能准确检索或拒答。验收评估读取现有缓存，缓存缺失时应报告阻塞，不能为验收重建现有缓存。

P1本次实际验收：`unittest` **23项全部通过**（`Ran 23 tests in 0.938s / OK`）；离线 `eval_retrieval.py` 退出码0，域内混合Top-5 **15/15**、域外拦截 **5/5**，与基线一致；该次缓存加载19.0ms、平均检索15.4ms（耗时仅供参考，不作性能承诺）。接口测试在获准的沙箱外本机环境运行，绕开沙箱对回环网络与系统临时目录的限制。未消耗真实大模型API额度，未更改评估脚本或为测试生成项目向量缓存。

## LangGraph 最小学习闭环

新增“学习小测 · 3题闭环”：根据目标选取已审核题，逐题作答、规则判分，最终展示逐题作答、知识点表现和有时间预算的复习计划。原P1问答与宣传首页保留。

### 启动与体验

```powershell
cd D:\zhujiao\physics-demo-20261009
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

浏览器强制刷新后，在原体验区下方找到“学习小测”。上传文件名及内容与现有缓存一致的 `1-2 圆周运动.pdf`，目标填写“圆周运动”即可开始3题；上传 `1-1 质点运动的描述.pdf`，目标填写“质点运动描述”即可开始另一组3题。也可同时上传两份。第一版按课程主题确定性选题，不是自由生成试卷。

题库6题均为 `approved`，来源按本地现有 `.npz` 的真实文档指纹、物理页码和原文片段核对：圆周运动第4/8/10页，质点运动第7/9/11页。数值题为基于课件公式自编，并非声称课件中已有同样数值的原题。题库保留证据供教师复核。

支持选择题与数值题。数值使用Decimal及绝对/相对容差判分；单位只支持白名单别名，不做任意单位换算。单位错误判错；表达式、NaN等非法输入返回400，不消耗本题作答机会。分数由规则计算，不能由模型修改。

3题完成后，逐题答案、解释与来源才进入完整报告。每个知识点样本少时标明“样本不足”，不把正确率当作掌握概率。计划优先安排错题知识点，总分钟数不超过剩余预算。DeepSeek仅辅助最终文字总结，失败或未配置时使用规则模板，仍可完成小测；学习总结不复用P1问答答案缓存，也不计入仅统计 `/api/chat` 的原有指标。

### 文件分工和依赖

- `question_bank.json`：正式题库，`public` 是公开题目；`grading`、`teaching` 由服务端保管，不作为静态资源提供。
- `learning_graph.py`：TypedDict状态、prepare / wait_answer / grade_and_record / build_report / build_plan节点。
- `learning_service.py`：题库校验、来源核对、Decimal判分、任务锁、SQLite提交回执与崩溃协调。
- `test_learning_flow.py`：真实LangGraph/SQLite测试、Mock模型、现有只读缓存集成测试。
- `server.py`：学习接口及可选的DeepSeek总结调用；`index.html`：学习面板与本机任务恢复入口。

仅新增两个直接依赖，已安装版本固定为 `langgraph==1.3.6` 和 `langgraph-checkpoint-sqlite==3.2.0`。它们会自动安装必要的传递依赖（包括langchain-core等），不是完整安装LangChain/LlamaIndex应用栈。不修改本地向量模型或重建课件索引。

### 暂停、恢复与存储

`wait_answer`每次仅调用一次interrupt，不执行选题、模型调用或业务写库；恢复后通过Command传入已验证答案。题目、来源和评分规则在任务开始时冻结。采用同步检查点写入，按题目ID保存结果并重算总分，避免累加计分。

运行数据统一保存至 `runtime/learning/learning.sqlite3`（包括SQLite可能生成的wal/shm文件），整个目录已被 `.gitignore` 忽略。包含学生答案与完整服务端状态，不应发布。SqliteSaver共享连接允许跨线程并由其内部锁同步访问；业务连接短事务、按次关闭。每个任务有独立RLock；只支持单进程本机演示，不能以此宣称多进程/公网部署安全。

浏览器只保存任务ID及尚未确认成功的提交。刷新后点击“恢复上次任务”；后台重启后依旧可恢复已保存的小测，无需重新上传冻结的课件。不要清理数据库或浏览器记录后再要求自动找到原任务。任务ID不是认证，当前没有多用户账户系统。

提交先持久化为accepted，再恢复图，最后保存completed回执后响应。同一提交ID同内容或同题同答案返回既有结果；改答案返回409。同一任务串行处理，重复计分由题目唯一记录避免。发生故障时用原提交ID重试：根据检查点决定恢复答案、继续未完成节点或只重建回执，不能盲目再次resume。未落检查点的模型调用在崩溃后仍可能重做，无法保证API请求恰好一次。

### 学习接口

| 接口 | 请求/结果 |
| --- | --- |
| `POST /api/learning/start` | `goal`、`docIds`、`time_budget_minutes`（整数1～180）；返回任务ID和第一题 |
| `POST /api/learning/answer` | `session_id`、`submission_id`、`question_id`、`answer`；返回反馈、下一题或报告 |
| `GET /api/learning/session/<id>` | 只读公开进度，不执行恢复或推进 |

选择题answer为 `{"option_id":"A"}`；数值题为 `{"value":"8","unit":"m/s²"}`。submission_id须在重试时保持不变。提交前不返回标准答案、评分规则、未来题目或完整State。

业务错误统一为 `{"error":{"code":"QUESTION_MISMATCH","message":"...","retryable":false}}`。参数400、任务/文档不存在404、重复冲突或乱序409、资料/题目不足422、限流429、任务/存储暂忙503、状态无法协调500。学习POST共享现有IP限流配额，但不改变P1统计口径。

### 验收

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m unittest test_api_p1.py -v
.\.venv\Scripts\python.exe -m unittest test_learning_flow.py -v
.\.venv\Scripts\python.exe eval_retrieval.py
```

学习测试覆盖两主题完整3题、数值容差/单位、私有字段隔离、题库冻结、临时SQLite重启、独立子进程恢复、重复/并发提交、五个崩溃窗口及最后一题报告恢复、模型失败模板降级。HTTP使用本机回环，数据库仅写临时目录，需允许这些操作；真实模型API不调用。

真实缓存集成直接调用 `retrieve_by_doc_ids(top_k=5)`，使用现有评估题及相同命中判据，验证15题命中和5题拦截，并核对6题来源及两个主题完整闭环；运行前后校验缓存文件清单和SHA-256未变。缺失模型或真实缓存会失败，不用skip掩盖。原 `eval_retrieval.py` 保留作为独立回归。

本次最终实测：P1 **23/23通过（0.706s）**，学习流程 **21/21通过（15.873s，含真实离线向量模型）**；独立检索评估混合Top-5 **15/15**、域外拦截 **5/5**，三项命令退出码均为0。另已通过Python编译检查、网页内联JavaScript语法检查、`pip check`和`git diff --check`。验收未调用真实大模型API，未验证真实模型服务的文字总结质量；网页尚未做浏览器视觉验收。
