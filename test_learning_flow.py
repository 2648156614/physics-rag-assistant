"""Learning acceptance: real LangGraph/SQLite, mock LLM, and read-only real RAG."""
import copy
import hashlib
import http.client
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from learning_service import LearningService, LearningError, load_bank, normalize_answer, grade
from learning_graph import public_question
import vector_store as vs

ROOT = Path(__file__).resolve().parent
BANK = load_bank(ROOT / 'question_bank.json')
IDS = sorted({s['doc_id'] for q in BANK['questions'] for s in q['teaching']['sources']})


def fixture_loader(doc_id):
    records = [{'name': s['document_name'], 'page': s['page'], 'text': s['evidence']}
               for q in BANK['questions'] for s in q['teaching']['sources'] if s['doc_id'] == doc_id]
    if not records:
        raise vs.DocumentNotFoundError('课件索引已失效，请重新上传 PDF')
    return records, None


def fixture_retriever(*args):
    return '已经核实的课件内容', [{'name': 'test.pdf', 'page': 1}]


def correct_answer(question):
    rules = question['grading']
    return {'option_id': rules['correct_option_id']} if rules['method'] == 'exact_option' else {'value': rules['expected_value'], 'unit': rules['canonical_unit']}


class InjectedCrash(RuntimeError):
    pass


class LearningFlowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'learning.sqlite3'
        self.services = []
        self.addCleanup(self.close_services)
        self.service = self.create()

    def close_services(self):
        for service in self.services:
            service.close()

    def create(self, **kwargs):
        options = dict(loader=fixture_loader, retriever=fixture_retriever)
        options.update(kwargs)
        service = LearningService(self.path, **options)
        self.services.append(service)
        return service

    def restart(self, **kwargs):
        self.close_services()
        self.services.clear()
        self.service = self.create(**kwargs)

    def start(self, **kwargs):
        return self.service.start(dict({'docIds': IDS, 'goal': '圆周运动', 'time_budget_minutes': 20}, **kwargs))

    def submission(self, view, submission_id='first', answer=None):
        question = next(q for q in BANK['questions'] if q['question_id'] == view['question']['question_id'])
        return {'session_id': view['session_id'], 'submission_id': submission_id,
                'question_id': question['question_id'], 'answer': answer or correct_answer(question)}

    def assert_error(self, status, code, call):
        with self.assertRaises(LearningError) as caught:
            call()
        self.assertEqual((caught.exception.status, caught.exception.code), (status, code))

    def assert_public(self, value):
        forbidden = {'grading', 'correct_option_id', 'expected_value', 'absolute_tolerance',
                     'relative_tolerance', 'evidence', 'question_snapshots', 'pending_submission'}
        def visit(item):
            if isinstance(item, dict):
                self.assertFalse(forbidden & item.keys())
                for child in item.values():
                    visit(child)
            elif isinstance(item, list):
                for child in item:
                    visit(child)
        visit(value)

    def test_three_questions_both_topics_report_and_budget(self):
        for goal in ('圆周运动', '质点运动描述'):
            with self.subTest(goal=goal):
                view = self.start(goal=goal)
                for i in range(3):
                    self.assert_public(view)
                    view = self.service.submit(self.submission(view, str(i)))
                self.assertEqual(view['phase'], 'completed')
                self.assertEqual(view['report']['total_score'], 3)
                self.assertEqual(view['report']['answered'], 3)
                self.assertEqual(len(view['report']['items']), 3)
                self.assertEqual(sum(s['minutes'] for s in view['plan']['steps']), view['plan']['remaining_minutes'])
                self.assertLessEqual(view['plan']['remaining_minutes'], 20)
                self.assertTrue(all('样本不足' in k['assessment'] for k in view['report']['knowledge'].values()))
                self.assert_public(view)

    def test_wrong_choice_and_wrong_unit_are_scored(self):
        view = self.start()
        view = self.service.submit(self.submission(view, answer={'option_id': 'A'}))
        self.assertFalse(view['feedback']['correct'])
        view = self.service.submit(self.submission(view, 'second', {'value': '8', 'unit': 'kg'}))
        self.assertEqual(view['feedback']['score'], 0)
        view = self.service.submit(self.submission(view, 'third'))
        self.assertEqual(view['report']['total_score'], 1)

    def test_numeric_tolerance_units_zero_and_bad_values(self):
        question = copy.deepcopy(BANK['questions'][1])
        for text, expected in [('8.01', True), ('7.99', True), ('8.011', False)]:
            answer = normalize_answer(question, {'value': text, 'unit': 'm/s²'})
            self.assertEqual(grade(question, answer)['correct'], expected)
        question['grading']['expected_value'] = '0'
        self.assertTrue(grade(question, normalize_answer(question, {'value': '0.01', 'unit': 'm/s²'}))['correct'])
        question['grading']['expected_value'] = '100'
        for value, expected in [('100.1', True), ('100.101', False)]:
            self.assertEqual(grade(question, normalize_answer(question, {'value': value, 'unit': 'm/s²'}))['correct'], expected)
        for bad in ('NaN', 'Infinity', '4*2', '', '1e999', '0x10'):
            self.assert_error(400, 'INVALID_ANSWER', lambda: normalize_answer(question, {'value': bad, 'unit': 'm/s²'}))

    def test_invalid_submission_does_not_advance(self):
        view = self.start()
        self.assert_error(400, 'INVALID_ANSWER', lambda: self.service.submit(self.submission(view, answer={'option_id': 'Z'})))
        self.assertEqual(self.service.get(view['session_id'])['answered'], 0)

    def test_duplicate_and_conflict_survive_restart(self):
        view = self.start()
        request = self.submission(view)
        first = self.service.submit(request)
        self.assertEqual(first, self.service.submit(request))
        self.restart()
        self.assertEqual(first, self.service.submit(request))
        self.assertEqual(first, self.service.submit(dict(request, submission_id='alias')))
        self.assert_error(409, 'IDEMPOTENCY_CONFLICT', lambda: self.service.submit(dict(request, answer={'option_id': 'A'})))
        self.assert_error(409, 'ANSWER_ALREADY_SUBMITTED', lambda: self.service.submit(dict(request, submission_id='other', answer={'option_id': 'A'})))
        self.assertEqual(self.service.get(view['session_id'])['answered'], 1)

    def test_restart_preserves_question_and_does_not_reselect(self):
        view = self.start()
        self.restart(retriever=Mock(side_effect=AssertionError('must not retrieve again')))
        self.assertEqual(view, self.service.get(view['session_id']))
        result = self.service.submit(self.submission(view))
        self.assertEqual(result['answered'], 1)

    def test_frozen_bank_after_restart(self):
        view = self.start()
        self.restart()
        for q in self.service.bank['questions']:
            q['public']['stem'] = 'changed'
        self.assertEqual(view['question'], self.service.get(view['session_id'])['question'])
        self.assertEqual(self.service.submit(self.submission(view))['answered'], 1)

    def test_crash_windows_reconciled_without_double_counting(self):
        for point in ('after_accept', 'before_grade', 'after_grade_checkpoint', 'after_graph', 'after_receipt'):
            with self.subTest(point=point):
                view = self.start()
                request = self.submission(view, point)
                pending = [point]
                def fault(location):
                    if pending and pending[0] == location:
                        pending.clear()
                        raise InjectedCrash(location)
                self.restart(fault=fault)
                with self.assertRaises(InjectedCrash):
                    self.service.submit(request)
                self.restart()
                result = self.service.submit(request)
                self.assertEqual(result['answered'], 1)
                self.assertEqual(result, self.service.submit(request))
                state = self.service.graph.get_state(self.service.config(view['session_id'])).values
                self.assertEqual(len(state['attempts']), 1)
                with self.service.db() as conn:
                    count = conn.execute('SELECT COUNT(*) FROM learning_submissions WHERE session_id=?', (view['session_id'],)).fetchone()[0]
                self.assertEqual(count, 1)

    def test_final_report_crash_recovery(self):
        view = self.start()
        for i in range(2):
            view = self.service.submit(self.submission(view, str(i)))
        request = self.submission(view, 'last')
        pending = [True]
        def fault(point):
            if point == 'after_grade_checkpoint' and pending:
                pending.clear()
                raise InjectedCrash()
        self.restart(fault=fault)
        with self.assertRaises(InjectedCrash):
            self.service.submit(request)
        self.restart()
        result = self.service.submit(request)
        self.assertEqual(result['report']['total_score'], 3)

    def test_concurrent_identical_and_different_submissions(self):
        for different in (False, True):
            view = self.start()
            request = self.submission(view)
            def submit(i):
                body = dict(request, submission_id=f'parallel-{i}')
                if different:
                    body['answer'] = {'option_id': 'B' if i == 0 else 'A'}
                try:
                    return self.service.submit(body)
                except LearningError as exc:
                    return exc.status
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(submit, range(2)))
            self.assertEqual(self.service.get(view['session_id'])['answered'], 1)
            if different:
                self.assertEqual(sum(r == 409 for r in results), 1)
            else:
                self.assertEqual(results[0], results[1])

    def test_two_tasks_concurrently_isolated(self):
        a, b = self.start(), self.start(goal='质点运动描述')
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(self.service.submit, [self.submission(a), self.submission(b)]))
        self.assertNotEqual(results[0]['session_id'], results[1]['session_id'])
        self.assertTrue(results[0]['question']['question_id'].startswith('circular'))
        self.assertTrue(results[1]['question']['question_id'].startswith('particle'))

    def test_model_failure_falls_back_without_losing_grades(self):
        self.restart(explain=Mock(side_effect=RuntimeError('model unavailable')))
        view = self.start(time_budget_minutes=1)
        for i in range(3):
            view = self.service.submit(self.submission(view, str(i)))
        self.assertEqual(view['report']['total_score'], 3)
        self.assertEqual(view['plan']['mode'], 'template')
        self.assertLessEqual(sum(s['minutes'] for s in view['plan']['steps']), 1)

    def test_no_evidence_insufficient_bank_and_invalid_input(self):
        self.service.retriever = lambda *a: ('', [])
        self.assert_error(422, 'INSUFFICIENT_EVIDENCE', self.start)
        self.service.retriever = fixture_retriever
        for q in self.service.bank['questions'][:2]:
            q['status'] = 'draft'
        self.assert_error(422, 'INSUFFICIENT_QUESTIONS', self.start)
        self.assert_error(400, 'INVALID_ARGUMENT', lambda: self.start(time_budget_minutes=0))
        self.assert_error(400, 'INVALID_ARGUMENT', lambda: self.start(docIds=['bad']))
        self.assert_error(404, 'SESSION_NOT_FOUND', lambda: self.service.get('a' * 32))

    def test_invalid_bank_rejected(self):
        for mutation in ('duplicate', 'option', 'negative_tolerance', 'source'):
            bank = copy.deepcopy(BANK)
            if mutation == 'duplicate':
                bank['questions'].append(bank['questions'][0])
            elif mutation == 'option':
                bank['questions'][0]['grading']['correct_option_id'] = 'Z'
            elif mutation == 'negative_tolerance':
                bank['questions'][1]['grading']['absolute_tolerance'] = '-1'
            else:
                bank['questions'][0]['teaching']['sources'] = []
            path = Path(self.directory.name) / 'bad.json'
            path.write_text(json.dumps(bank), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_bank(path)

    def test_wrong_question_and_missing_checkpoint(self):
        view = self.start()
        request = self.submission(view)
        request['question_id'] = 'circular-003'
        request['answer'] = {'value': '6', 'unit': 'm/s'}
        self.assert_error(409, 'QUESTION_MISMATCH', lambda: self.service.submit(request))
        self.service.saver.delete_thread(view['session_id'])
        self.assert_error(500, 'STATE_INCONSISTENT', lambda: self.service.get(view['session_id']))

    def test_storage_busy_and_session_lock(self):
        with patch('learning_service.sqlite3.connect', side_effect=sqlite3.OperationalError('locked')):
            self.assert_error(503, 'STORAGE_BUSY', lambda: self.service.get('a' * 32))
        view = self.start()
        started, release = threading.Event(), threading.Event()
        def hold():
            with self.service.task_lock(view['session_id']):
                started.set()
                release.wait(5)
        worker = threading.Thread(target=hold)
        worker.start()
        started.wait(2)
        try:
            self.assert_error(503, 'SESSION_BUSY', lambda: self.service.get(view['session_id']))
        finally:
            release.set()
            worker.join()

    def test_independent_process_restores_checkpoint(self):
        view = self.start()
        self.close_services()
        self.services.clear()
        code = ('import json,sys; from learning_service import LearningService; '
                's=LearningService(sys.argv[1]); print(json.dumps(s.get(sys.argv[2]))); s.close()')
        result = subprocess.run([sys.executable, '-B', '-c', code, str(self.path), view['session_id']],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['question'], view['question'])

    def test_http_routes_hide_answers_and_return_error_codes(self):
        import server
        class Quiet(server.Handler):
            def log_message(self, *args):
                pass
        httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), Quiet)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        def request(method, path, body=None):
            conn = http.client.HTTPConnection(*httpd.server_address, timeout=5)
            try:
                conn.request(method, path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'})
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()
        with patch.object(server, 'get_learning_service', return_value=self.service), patch.object(server, 'RATE_LIMITER', server.SlidingWindowLimiter(0)):
            thread.start()
            try:
                status, view = request('POST', '/api/learning/start', {'goal': '圆周运动', 'docIds': IDS, 'time_budget_minutes': 20})
                self.assertEqual(status, 200)
                self.assert_public(view)
                self.assertEqual(request('GET', '/question_bank.json')[0], 404)
                status, value = request('POST', '/api/learning/answer', self.submission(view))
                self.assertEqual(status, 200)
                self.assert_public(value)
                self.assertEqual(request('GET', '/api/learning/session/' + view['session_id'])[1]['answered'], 1)
                status, error = request('POST', '/api/learning/start', {'goal': '', 'docIds': []})
                self.assertEqual(status, 400)
                self.assertEqual(error['error']['code'], 'INVALID_ARGUMENT')
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join()


class RealCacheIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        cls.before = cls.cache_digest()
        cls.ids = [p.stem for p in sorted(vs.CACHE.glob('*.npz'))]
        if len(cls.ids) < 4:
            raise RuntimeError('真实缓存不足；完整验收不能跳过')

    @staticmethod
    def cache_digest():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in vs.CACHE.glob('*') if p.is_file()}

    def test_approved_bank_sources_match_real_pages(self):
        self.assertGreaterEqual(sum(q['status'] == 'approved' for q in BANK['questions']), 6)
        for question in BANK['questions']:
            for source in question['teaching']['sources']:
                records, _ = vs.load_by_doc_id(source['doc_id'])
                self.assertTrue(any(r['name'] == source['document_name'] and r['page'] == source['page'] and r['text'] == source['evidence'] for r in records))

    def test_actual_retrieve_by_doc_ids_fifteen_hits_five_blocks(self):
        from eval_retrieval import IN_DOMAIN_CASES, OUT_OF_DOMAIN_CASES, is_hit
        hits = blocked = 0
        with patch.object(vs, 'index_document', side_effect=AssertionError('must not rebuild')):
            for case in IN_DOMAIN_CASES:
                vs.MEMORY.clear()
                context, sources = vs.retrieve_by_doc_ids(self.ids, case['q'], [], top_k=5)
                selected = [{'name': match[0], 'text': match[1]} for match in
                            re.findall(r'【(.*?)，第\d+页】\n(.*?)(?=\n\n【|\Z)', context, re.S)]
                hits += int(is_hit(list(range(len(selected))), selected, case))
            for question in OUT_OF_DOMAIN_CASES:
                blocked += int(not vs.retrieve_by_doc_ids(self.ids, question, [], top_k=5)[1])
        self.assertEqual((hits, blocked), (15, 5))
        self.assertEqual(self.before, self.cache_digest())

    def test_real_documents_run_full_learning_cycle_without_api(self):
        with tempfile.TemporaryDirectory() as directory:
            service = LearningService(Path(directory) / 'real.sqlite3')
            try:
                for goal in ('圆周运动', '质点运动描述'):
                    view = service.start({'goal': goal, 'docIds': self.ids, 'time_budget_minutes': 20})
                    for i in range(3):
                        q = next(q for q in BANK['questions'] if q['question_id'] == view['question']['question_id'])
                        view = service.submit({'session_id': view['session_id'], 'submission_id': str(i),
                                               'question_id': q['question_id'], 'answer': correct_answer(q)})
                    self.assertEqual(view['report']['total_score'], 3)
            finally:
                service.close()
        self.assertEqual(self.before, self.cache_digest())


if __name__ == '__main__':
    unittest.main()
