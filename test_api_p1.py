"""P1 acceptance tests. No real model API, model download, or project cache writes."""
import base64
import http.client
import io
import json
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import server
import vector_store as vs

DOC_ID = 'a' * 64
SOURCES = [{'name': '课程.pdf', 'page': 2}]
FIELDS = {'total_requests', 'cache_hits', 'cache_hit_rate', 'ood_blocked',
          'rate_limited', 'upstream_errors', 'avg_retrieve_ms', 'avg_ttft_ms',
          'total_prompt_tokens', 'total_completion_tokens', 'token_usage_estimated'}


def json_response(answer='简短回答：速度方向改变。', finish='stop', usage=True):
    result = {'choices': [{'message': {'content': answer}, 'finish_reason': finish}]}
    if usage:
        result['usage'] = {'prompt_tokens': 100, 'completion_tokens': 20}
    return io.BytesIO(json.dumps(result).encode())


def stream_response(finish='stop', done=True, usage=True, answer='简短回答：速度方向改变。'):
    items = [{'choices': [{'index': 0, 'delta': {'content': answer}, 'finish_reason': None}]}]
    if finish:
        items.append({'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]})
    if usage:
        items.append({'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 20}})
    text = ''.join('data: ' + json.dumps(x) + '\n\n' for x in items)
    if done:
        text += 'data: [DONE]\n\n'
    return io.BytesIO(text.encode())


class QuietHandler(server.Handler):
    def log_message(self, *args):
        pass


class APITests(unittest.TestCase):
    def setUp(self):
        for target, value in (
            ('ANSWER_CACHE', server.TTLCache()), ('RATE_LIMITER', server.SlidingWindowLimiter(0)),
            ('STATS', server.Metrics())):
            p = patch.object(server, target, value)
            p.start()
            self.addCleanup(p.stop)
        env = patch.dict('os.environ', {'MODEL_API_KEY': 'unit-test-placeholder',
            'MODEL_NAME': 'unit-model', 'MODEL_BASE_URL': 'https://unit.invalid/v1',
            'UPSTREAM_RETRY_BACKOFF': '0'})
        env.start()
        self.addCleanup(env.stop)
        self.load = self.mock('load_by_doc_id', return_value=([], []))
        self.retrieve = self.mock('retrieve_by_doc_ids', return_value=('课件原文', SOURCES))
        self.legacy = self.mock('retrieve_vectors', return_value=('旧版课件', SOURCES))
        p = patch('server.urllib.request.urlopen', side_effect=lambda *a, **kw: json_response())
        self.upstream = p.start()
        self.addCleanup(p.stop)
        self.httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), QuietHandler)
        self.worker = threading.Thread(target=self.httpd.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.worker.start()
        self.addCleanup(self.stop_server)

    def mock(self, name, **kw):
        p = patch.object(server, name, **kw)
        value = p.start()
        self.addCleanup(p.stop)
        return value

    def stop_server(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.worker.join(timeout=2)

    def request(self, body=None, path='/api/chat', method='POST'):
        connection = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        try:
            connection.request(method, path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'})
            response = connection.getresponse()
            status, content_type, raw = response.status, response.getheader('Content-Type'), response.read().decode()
            if 'text/event-stream' in content_type:
                value = [json.loads(line[5:].strip()) for line in raw.splitlines() if line.startswith('data:')]
            else:
                value = json.loads(raw)
            return status, value
        finally:
            connection.close()

    def chat(self, **kw):
        return self.request(dict({'docIds': [DOC_ID], 'question': '加速度是什么？', 'history': []}, **kw))

    def stats(self):
        status, data = self.request(path='/api/stats', method='GET')
        self.assertEqual(status, 200)
        self.assertEqual(set(data), FIELDS)
        return data

    def test_doc_ids_success_and_missing(self):
        status, result = self.chat()
        self.assertEqual(status, 200)
        self.assertEqual(result['sources'], SOURCES)
        self.load.side_effect = vs.DocumentNotFoundError('课件索引已失效，请重新上传 PDF')
        self.assertEqual(self.chat()[0], 404)  # even with a warm answer cache
        self.assertEqual(self.upstream.call_count, 1)
        self.assertEqual(self.stats()['total_requests'], 2)

    def test_doc_ids_strict_validation_no_legacy_fallback(self):
        for bad in ([], None, DOC_ID, ['x' * 64], ['a' * 63], [1], ['../' + 'a' * 61]):
            with self.subTest(bad=bad):
                self.assertEqual(self.chat(docIds=bad, documents=[{'name': 'x', 'pages': []}])[0], 400)
        self.legacy.assert_not_called()
        self.upstream.assert_not_called()
        self.assertEqual(self.stats()['total_requests'], 0)
        self.assertEqual(self.chat(docIds=[DOC_ID.upper()])[0], 200)
        self.load.assert_called_with(DOC_ID)

    def test_parameter_failures_not_counted(self):
        for overrides in ({'question': ''}, {'history': [1]}, {'language': None},
                          {'preference': []}, {'stream': 'true'}, {'question': 42}):
            self.assertEqual(self.chat(**overrides)[0], 400)
        self.assertEqual(self.request([])[0], 400)
        self.assertEqual(self.stats()['total_requests'], 0)

    def test_first_turn_cache_and_normalized_question(self):
        self.assertEqual(self.chat(question='  explain   velocity  ')[0], 200)
        status, result = self.chat(question='explain velocity')
        self.assertEqual(status, 200)
        self.assertTrue(result['cached'])
        self.assertEqual(self.upstream.call_count, 1)
        self.assertEqual(self.retrieve.call_count, 1)
        self.assertEqual(self.load.call_count, 2)
        self.assertEqual(self.stats()['cache_hit_rate'], .5)

    def test_history_and_legacy_do_not_cache(self):
        for _ in range(2):
            self.assertEqual(self.chat(history=[{'role': 'user', 'content': '上个问题'}])[0], 200)
        legacy = {'question': '解释速度', 'documents': [{'name': 'x.pdf', 'pages': [{'page': 1, 'text': '速度'}]}]}
        for _ in range(2):
            self.assertEqual(self.request(legacy)[0], 200)
        self.assertEqual(self.upstream.call_count, 4)
        self.assertEqual(self.legacy.call_count, 2)
        self.assertEqual(self.stats()['cache_hits'], 0)

    def test_rate_limit_third_request(self):
        server.RATE_LIMITER = server.SlidingWindowLimiter(2)
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.chat(), (429, {'error': '请求过于频繁，请稍后再试。'}))
        stats = self.stats()
        self.assertEqual((stats['total_requests'], stats['rate_limited'], stats['cache_hits']), (3, 1, 1))

    def test_retry_502_then_success_and_401_no_retry(self):
        self.upstream.side_effect = [urllib.error.HTTPError('https://unit.invalid', 502, 'bad', {}, None), json_response()]
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.upstream.call_count, 2)
        self.upstream.reset_mock()
        self.upstream.side_effect = urllib.error.HTTPError('https://unit.invalid', 401, 'unauthorized', {}, None)
        self.assertEqual(self.chat(question='其他问题')[0], 502)
        self.assertEqual(self.upstream.call_count, 1)
        self.assertEqual(self.stats()['upstream_errors'], 1)

    def test_upstream_exhaustion_counted_once(self):
        self.upstream.side_effect = urllib.error.URLError('offline')
        self.assertEqual(self.chat()[0], 502)
        self.assertEqual(self.upstream.call_count, 3)
        self.assertEqual(self.stats()['upstream_errors'], 1)

    def test_stream_connection_retry_before_headers(self):
        self.upstream.side_effect = [TimeoutError(), stream_response()]
        status, values = self.chat(stream=True)
        self.assertEqual(status, 200)
        self.assertEqual(values[-1]['type'], 'done')
        self.assertEqual(self.upstream.call_count, 2)
        self.assertEqual(self.stats()['upstream_errors'], 0)

    def test_stream_cached_events_and_usage(self):
        self.upstream.side_effect = lambda *a, **kw: stream_response()
        status, first = self.chat(stream=True)
        self.assertEqual(status, 200)
        self.assertEqual(first[-1]['type'], 'done')
        status, cached = self.chat(stream=True)
        self.assertEqual(status, 200)
        self.assertEqual([v['type'] for v in cached], ['sources', 'delta', 'done'])
        self.assertTrue(cached[1]['cached'])
        self.assertTrue(cached[2]['cached'])
        self.assertEqual(self.upstream.call_count, 1)
        payload = json.loads(self.upstream.call_args.args[0].data)
        self.assertEqual(payload['stream_options'], {'include_usage': True})
        stats = self.stats()
        self.assertEqual((stats['total_prompt_tokens'], stats['total_completion_tokens'], stats['token_usage_estimated']), (100, 20, 0))

    def test_stream_length_truncation_not_cached(self):
        self.upstream.side_effect = lambda *a, **kw: stream_response(finish='length')
        for _ in range(2):
            status, values = self.chat(stream=True)
            self.assertEqual(status, 200)
            self.assertIn('warning', [v['type'] for v in values])
        self.assertEqual(self.upstream.call_count, 2)
        self.assertEqual(server.STATS.ttft_count, 0)
        self.assertEqual(self.stats()['cache_hits'], 0)

    def test_stream_missing_finish_done_or_error_not_cached(self):
        for finish, done in ((None, True), ('stop', False), ('content_filter', True)):
            with self.subTest(finish=finish, done=done):
                self.upstream.reset_mock()
                self.upstream.side_effect = lambda *a, **kw: stream_response(finish=finish, done=done)
                for _ in range(2):
                    status, values = self.chat(stream=True)
                    self.assertEqual(status, 200)
                    self.assertEqual(values[-1]['type'], 'error')
                self.assertEqual(self.upstream.call_count, 2)  # no retry after headers
        self.assertEqual(self.stats()['cache_hits'], 0)
        self.assertEqual(self.stats()['upstream_errors'], 6)

    def test_stream_connection_interrupted_not_retried(self):
        class Broken(io.BytesIO):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
                raise urllib.error.URLError('connection dropped')
        self.upstream.side_effect = lambda *a, **kw: Broken()
        for _ in range(2):
            status, values = self.chat(stream=True)
            self.assertEqual(status, 200)
            self.assertEqual(values[-1]['type'], 'error')
        class Reset(Broken):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
                raise ConnectionResetError('upstream reset')
        self.upstream.side_effect = lambda *a, **kw: Reset()
        self.assertEqual(self.chat(stream=True)[1][-1]['type'], 'error')
        self.assertEqual(self.upstream.call_count, 3)
        self.assertEqual(self.stats()['upstream_errors'], 3)

    def test_nonstream_truncated_missing_finish_empty_not_cached(self):
        for finish, answer in (('length', '部分答案'), (None, '答案'), ('stop', '')):
            self.upstream.reset_mock()
            self.upstream.side_effect = lambda *a, **kw: json_response(finish=finish, answer=answer)
            for _ in range(2):
                self.assertEqual(self.chat()[0], 200 if finish == 'length' else 502)
            self.assertEqual(self.upstream.call_count, 2)
        self.assertEqual(self.stats()['cache_hits'], 0)

    def test_stats_exact_counts_and_estimation(self):
        self.chat()
        self.chat()
        self.assertEqual(self.chat(docIds=[])[0], 400)
        self.retrieve.return_value = ('', [])
        self.chat(question='域外问题')
        self.retrieve.return_value = ('课件原文', SOURCES)
        self.upstream.side_effect = lambda *a, **kw: json_response(answer='12345678', usage=False)
        self.chat(question='无usage回答')
        payload = json.loads(self.upstream.call_args.args[0].data)
        estimated_prompt = max(1, len(''.join(m['content'] for m in payload['messages'])) // 2)
        server.RATE_LIMITER = server.SlidingWindowLimiter(1)
        server.RATE_LIMITER.allow('127.0.0.1')
        self.assertEqual(self.chat()[0], 429)
        stats = self.stats()
        self.assertEqual(stats['total_requests'], 5)
        self.assertEqual(stats['cache_hits'], 1)
        self.assertEqual(stats['cache_hit_rate'], .2)
        self.assertEqual(stats['ood_blocked'], 1)
        self.assertEqual(stats['rate_limited'], 1)
        self.assertEqual(stats['upstream_errors'], 0)
        self.assertEqual(stats['total_prompt_tokens'], 100 + estimated_prompt)
        self.assertEqual(stats['total_completion_tokens'], 24)
        self.assertEqual(stats['token_usage_estimated'], 1)
        self.assertEqual(server.STATS.retrieve_count, 3)
        self.assertEqual(server.STATS.ttft_count, 2)
        self.assertGreaterEqual(stats['avg_ttft_ms'], 0)
        self.assertGreaterEqual(stats['avg_retrieve_ms'], 0)

    def test_stream_estimated_usage(self):
        self.upstream.side_effect = lambda *a, **kw: stream_response(usage=False)
        self.chat(stream=True)
        payload = json.loads(self.upstream.call_args.args[0].data)
        stats = self.stats()
        self.assertEqual(stats['total_prompt_tokens'], max(1, len(''.join(m['content'] for m in payload['messages'])) // 2))
        self.assertEqual(stats['total_completion_tokens'], max(1, len('简短回答：速度方向改变。') // 2))
        self.assertEqual(stats['token_usage_estimated'], 1)

    def test_upload_returns_doc_id_with_compatible_fields(self):
        page = Mock()
        page.extract_text.return_value = '课程正文'
        with patch.object(server, 'PdfReader', return_value=Mock(pages=[page])), patch.object(server, 'index_document', return_value=([{}], None, True)):
            status, result = self.request({'name': '课程.pdf', 'data': base64.b64encode(b'fake-pdf').decode()}, '/api/pdf')
        self.assertEqual(status, 200)
        self.assertEqual(result['docId'], vs.identity(result))
        self.assertEqual(result['vectorChunks'], 1)
        self.assertTrue(result['vectorCached'])
        self.assertEqual(result['emptyPages'], 0)
        self.assertEqual(result['pages'], [{'page': 1, 'text': '课程正文'}])


class CacheRetryTests(unittest.TestCase):
    def test_ttl_lru_and_copy_isolation(self):
        now = [0]
        cache = server.TTLCache(ttl=10, maxsize=2, clock=lambda: now[0])
        cache.put('a', {'items': []})
        cache.put('b', 2)
        cache.get('a')['items'].append(1)
        cache.put('c', 3)
        self.assertIsNone(cache.get('b'))
        self.assertEqual(cache.get('a'), {'items': []})
        now[0] = 10
        self.assertIsNone(cache.get('a'))
        self.assertIsNone(cache.get('c'))

    def test_cache_key_isolation(self):
        args = [[DOC_ID], 'zh', '', ' a  b ', 'model', 'https://unit.invalid']
        original = server.answer_cache_key(*args)
        normalized = list(args)
        normalized[3] = 'a b'
        self.assertEqual(original, server.answer_cache_key(*normalized))
        for index, value in ((0, ['b' * 64]), (1, 'en'), (2, '偏好'), (4, 'other'), (5, 'https://other.invalid')):
            changed = list(args)
            changed[index] = value
            self.assertNotEqual(original, server.answer_cache_key(*changed))
        with patch.object(server, 'PROMPT_VERSION', 'next'):
            self.assertNotEqual(original, server.answer_cache_key(*args))

    def test_sliding_window_boundary_and_disabled(self):
        now = [0]
        limiter = server.SlidingWindowLimiter(2, lambda: now[0])
        self.assertTrue(limiter.allow('ip'))
        self.assertTrue(limiter.allow('ip'))
        self.assertFalse(limiter.allow('ip'))
        now[0] = 60
        self.assertTrue(limiter.allow('ip'))
        self.assertTrue(server.SlidingWindowLimiter(0).allow('ip'))

    def test_retry_codes_network_and_backoff(self):
        for code in (429, 502, 503, 504, 400, 401, 403):
            retry = code in (429, 502, 503, 504)
            with patch('server.urllib.request.urlopen', side_effect=urllib.error.HTTPError('https://unit.invalid', code, 'error', {}, None)) as upstream, patch('server.time.sleep') as sleep:
                with self.assertRaises(urllib.error.HTTPError):
                    server.open_upstream(None, backoff=1)
                self.assertEqual(upstream.call_count, 3 if retry else 1)
                self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2] if retry else [])
        for error in (urllib.error.URLError('offline'), TimeoutError()):
            with patch('server.urllib.request.urlopen', side_effect=[error, json_response()]) as upstream, patch('server.time.sleep'):
                with server.open_upstream(None, backoff=0):
                    pass
                self.assertEqual(upstream.call_count, 2)

    def test_thread_safe_cache_and_counters(self):
        cache, metrics = server.TTLCache(maxsize=20), server.Metrics()
        def work(i):
            cache.put(str(i % 20), {'value': i})
            cache.get(str(i % 20))
            metrics.add('total_requests')
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(work, range(500)))
        self.assertEqual(metrics.snapshot()['total_requests'], 500)
        self.assertLessEqual(len(cache.data), 20)


class VectorIDTests(unittest.TestCase):
    def test_disk_memory_missing_corrupt_and_shared_retrieval(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(vs, 'CACHE', Path(directory)), patch.object(vs, 'MEMORY', {}):
            records = [{'name': 'test.pdf', 'page': 1, 'text': '向心加速度'}]
            matrix = np.array([[1., 0.]], dtype='float32')
            path = Path(directory) / (DOC_ID + '.npz')
            np.savez_compressed(path, vectors=matrix, metadata=np.array(json.dumps(records)))
            before = path.read_bytes()
            self.assertEqual(vs.load_by_doc_id(DOC_ID)[0], records)
            with patch.object(np, 'load', side_effect=AssertionError('memory hit must not read disk')):
                self.assertEqual(vs.load_by_doc_id(DOC_ID)[0], records)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(vs.DocumentNotFoundError):
                vs.load_by_doc_id('b' * 64)
            with self.assertRaises(ValueError):
                vs.load_by_doc_id('../bad')
            bad = Path(directory) / ('c' * 64 + '.npz')
            bad.write_bytes(b'invalid cache')
            with self.assertRaises(vs.VectorError):
                vs.load_by_doc_id('c' * 64)
            self.assertEqual(bad.read_bytes(), b'invalid cache')
            encoder = Mock()
            encoder.tokenizer.encode.return_value = [1]
            encoder.tokenizer.decode.return_value = '问题'
            encoder.encode.return_value = np.array([[1., 0.]])
            with patch.object(vs, 'model', return_value=encoder), patch.object(vs, 'index_document', return_value=(records, matrix, True)):
                by_id = vs.retrieve_by_doc_ids([DOC_ID], '加速度', [])
                legacy = vs.retrieve_vectors([{}], '加速度', [])
                self.assertEqual(by_id, legacy)
                self.assertEqual(by_id[1], [{'name': 'test.pdf', 'page': 1}])
                self.assertEqual(vs.retrieve_by_doc_ids([DOC_ID], '加速度', [], min_similarity=1.2)[1], [])


if __name__ == '__main__':
    unittest.main()
