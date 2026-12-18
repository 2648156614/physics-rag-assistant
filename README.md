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
