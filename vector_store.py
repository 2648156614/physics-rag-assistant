"""本地CPU向量检索。课件缓存仅保存于项目目录，不调用Embedding API。"""
import hashlib
import json
import os
import re
import threading
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'vector_data'
MODEL_NAME = os.getenv('EMBED_MODEL', 'BAAI/bge-small-zh-v1.5')
MIN_SIMILARITY = float(os.getenv('VECTOR_MIN_SIMILARITY', '0.53'))
LOCK = threading.RLock()
MODEL = None
MEMORY = {}

class VectorError(Exception):
    pass


class DocumentNotFoundError(VectorError):
    pass


def get_document_id(document):
    return identity(document)


def load_by_doc_id(doc_id):
    """Read-only lookup: never rebuild or create a cache file."""
    import numpy as np
    if not isinstance(doc_id, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', doc_id):
        raise ValueError('docId必须为64位十六进制字符串')
    doc_id = doc_id.lower()
    with LOCK:
        if doc_id in MEMORY:
            return MEMORY[doc_id]
        path = CACHE / (doc_id + '.npz')
        if not path.is_file():
            raise DocumentNotFoundError('课件索引已失效，请重新上传 PDF')
        try:
            with np.load(path, allow_pickle=False) as data:
                records = json.loads(str(data['metadata'].item()))
                vectors = data['vectors'].copy()
            if not isinstance(records, list) or not records or vectors.ndim != 2 or len(records) != len(vectors) or not np.isfinite(vectors).all():
                raise ValueError('Invalid cache')
            if any(not isinstance(r, dict) or not isinstance(r.get('text'), str) or not isinstance(r.get('name'), str) or not isinstance(r.get('page'), int) for r in records):
                raise ValueError('Invalid metadata')
        except Exception as exc:
            raise VectorError('课件索引损坏，请重新上传 PDF；不会自动重建缓存') from exc
        MEMORY[doc_id] = records, vectors
        return records, vectors

def model():
    global MODEL
    if MODEL is None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            print('加载本地向量模型；首次启动需要联网下载，请耐心等待。', flush=True)
            MODEL = SentenceTransformer(MODEL_NAME, device='cpu', cache_folder=str(ROOT / 'model_cache'), trust_remote_code=False)
            MODEL.max_seq_length = 512
        except Exception as exc:
            raise VectorError('本地向量模型加载失败。请安装新版requirements.txt，并检查能否从Hugging Face下载模型。终端会显示详细错误。') from exc
    return MODEL

def identity(document):
    data = json.dumps({'model': MODEL_NAME, 'version': 1, 'name': document['name'], 'pages': document['pages']}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()

def chunks(document, encoder):
    output = []
    for page in document['pages']:
        text = page.get('text', '').strip()
        start = 0
        while start < len(text):
            end = min(start + 400, len(text))
            # 优先在句末或换行切分，所有片段保留原文和物理页码。
            if end < len(text):
                stops = [text.rfind(s, start + 200, end) for s in ('\n', '。', '；', '. ')]
                boundary = max(stops)
                if boundary > start:
                    end = boundary + 1
            while len(encoder.tokenizer.encode(text[start:end], add_special_tokens=False)) > 450:
                end = start + max(1, (end-start)//2)
            value = text[start:end].strip()
            if value:
                output.append({'name': document['name'], 'page': int(page['page']), 'text': value})
            if end >= len(text):
                break
            start = max(start + 1, end - 50)
    return output

def index_document(document):
    import numpy as np
    with LOCK:
        key = identity(document)
        if key in MEMORY:
            records, vectors = MEMORY[key]
            return records, vectors, True
        CACHE.mkdir(exist_ok=True)
        path = CACHE / (key + '.npz')
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    records = json.loads(str(data['metadata'].item()))
                    vectors = data['vectors'].copy()
                if vectors.ndim != 2 or len(records) != len(vectors) or not np.isfinite(vectors).all():
                    raise ValueError('Invalid cache')
                MEMORY[key] = (records, vectors)
                return records, vectors, True
            except Exception:
                print('向量缓存无效，正在重新生成：', document['name'], flush=True)
        encoder = model()
        records = chunks(document, encoder)
        if not records:
            raise VectorError('课件没有可向量化的文字。')
        print(f'正在向量化 {document["name"]}：{len(records)}个片段', flush=True)
        vectors = encoder.encode([r['text'] for r in records], batch_size=8, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True).astype('float32')
        temporary = CACHE / (key + '.tmp.npz')
        np.savez_compressed(temporary, vectors=vectors, metadata=np.array(json.dumps(records, ensure_ascii=False)))
        temporary.replace(path)
        MEMORY[key] = (records, vectors)
        return records, vectors, False

def keywords(text):
    text = text.lower()
    result = set(re.findall(r'[a-z0-9_]+', text))
    for run in re.findall(r'[\u4e00-\u9fff]+', text):
        result.update(run[i:i+2] for i in range(len(run)-1))
    return result

def retrieve_vectors(documents, question, history, min_similarity=None, top_k=12):
    # Keep the existing public signature and index_document three-tuple unchanged.
    with LOCK:
        records, matrices = [], []
        for doc in documents:
            parts, vectors, _ = index_document(doc)
            records.extend(parts)
            matrices.append(vectors)
        return _retrieve(records, matrices, question, history, min_similarity, top_k)


def retrieve_by_doc_ids(doc_ids, question, history, min_similarity=None, top_k=12):
    with LOCK:
        records, matrices = [], []
        for doc_id in dict.fromkeys(doc_ids):
            parts, vectors = load_by_doc_id(doc_id)
            records.extend(parts)
            matrices.append(vectors)
        return _retrieve(records, matrices, question, history, min_similarity, top_k)


def _retrieve(records, matrices, question, history, min_similarity=None, top_k=12):
    import numpy as np
    threshold = MIN_SIMILARITY if min_similarity is None else float(min_similarity)
    if not records:
        return '', []
    query = question
    if len(question.strip()) < 16:
        previous = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
        query = previous[-500:] + '\n' + question
    encoder = model()
    query = encoder.tokenizer.decode(encoder.tokenizer.encode(query, add_special_tokens=False)[:420], skip_special_tokens=True)
    vector = encoder.encode(['为这个句子生成表示以用于检索相关文章：' + query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
    similarities = np.concatenate(matrices) @ vector
    words = keywords(question)
    lexical = [len(words & keywords(r['text'])) / max(len(words), 1) for r in records]
    # 两条检索路径以排名融合，分数不是答案正确的概率。
    semantic_order = np.argsort(-similarities)
    lexical_order = sorted(range(len(records)), key=lambda i: lexical[i], reverse=True)
    scores = np.zeros(len(records))
    for rank, i in enumerate(semantic_order):
        scores[i] += 1 / (60 + rank + 1)
    for rank, i in enumerate(lexical_order):
        if lexical[i] > 0:
            scores[i] += 1 / (60 + rank + 1)
    # 过滤低相关片段：仅保留语义相似度达标，或词法重合度较高且有一定语义相关的片段
    candidates = [
        int(i) for i in np.argsort(-scores)
        if float(similarities[int(i)]) >= threshold or (lexical[int(i)] >= 0.4 and float(similarities[int(i)]) >= threshold - 0.1)
    ]
    selected = candidates[:top_k]
    if not selected:
        return '', []
    context, sources, seen = [], [], set()
    for i in selected:
        record = records[i]
        context.append(f'【{record["name"]}，第{record["page"]}页】\n{record["text"]}')
        key = (record['name'], record['page'])
        if key not in seen:
            sources.append({'name': key[0], 'page': key[1]})
            seen.add(key)
    return '\n\n'.join(context), sources
