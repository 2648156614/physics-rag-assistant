"""Single-process learning service. SQLite receipts reconcile graph/HTTP crash gaps."""
import copy
import hashlib
import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from learning_graph import build_graph, public_question, public_sources
from vector_store import load_by_doc_id, retrieve_by_doc_ids, DocumentNotFoundError

ROOT = Path(__file__).resolve().parent


class LearningError(Exception):
    def __init__(self, status, code, message, retryable=False):
        self.status, self.code, self.message, self.retryable = status, code, message, retryable
        super().__init__(message)


def fail(status, code, message, retryable=False):
    raise LearningError(status, code, message, retryable)


def decimal_value(value):
    if not isinstance(value, str) or len(value) > 80 or not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?', value.strip()):
        fail(400, 'INVALID_ANSWER', '请输入有限数值，不支持表达式。')
    try:
        number = Decimal(value.strip())
        if not number.is_finite() or abs(number) > Decimal('1e100'):
            raise InvalidOperation()
        return number
    except InvalidOperation:
        fail(400, 'INVALID_ANSWER', '数值超出支持范围。')


def normalize_answer(question, answer):
    if not isinstance(answer, dict):
        fail(400, 'INVALID_ANSWER', '答案格式不正确。')
    if question['public']['type'] == 'single_choice':
        if set(answer) != {'option_id'} or answer['option_id'] not in [o['id'] for o in question['public']['options']]:
            fail(400, 'INVALID_ANSWER', '请选择有效选项。')
        return {'option_id': answer['option_id']}
    if set(answer) != {'value', 'unit'} or not isinstance(answer['unit'], str) or not 1 <= len(answer['unit']) <= 40:
        fail(400, 'INVALID_ANSWER', '请输入数值和单位。')
    number = decimal_value(answer['value'])
    unit = answer['unit'].strip()
    if not unit:
        fail(400, 'INVALID_ANSWER', '答案单位不能为空。')
    if unit in question['grading']['accepted_units']:
        unit = question['grading']['canonical_unit']
    with localcontext() as context:
        context.prec = 128
        return {'value': str(number.normalize()) if number else '0', 'unit': unit}


def grade(question, answer):
    rules = question['grading']
    if rules['method'] == 'exact_option':
        correct = answer['option_id'] == rules['correct_option_id']
        tag = question['teaching'].get('wrong_option_tags', {}).get(answer['option_id'], '概念需要复习')
    else:
        expected = Decimal(rules['expected_value'])
        with localcontext() as context:
            context.prec = 128
            tolerance = max(Decimal(rules['absolute_tolerance']), abs(expected) * Decimal(rules['relative_tolerance']))
            correct = abs(Decimal(answer['value']) - expected) <= tolerance and answer['unit'] == rules['canonical_unit']
        tag = '请检查公式、计算和单位'
    return {'score': question['max_score'] if correct else 0, 'correct': correct,
            'error_tag': None if correct else tag, 'explanation': question['teaching']['explanation'],
            'sources': public_sources(question)}


def load_bank(path):
    bank = json.loads(Path(path).read_text(encoding='utf-8'))
    def require(condition):
        if not condition:
            raise ValueError('Invalid question bank')
    try:
        require(bank['schema_version'] == 1 and isinstance(bank['bank_version'], str))
        seen = set()
        for q in bank['questions']:
            require(isinstance(q['question_id'], str) and q['question_id'] not in seen)
            seen.add(q['question_id'])
            require(q['status'] in ('draft', 'approved') and type(q['revision']) is int and q['revision'] > 0)
            require(q['topic'] in ('circle', 'particle') and q['knowledge_ids'] and q['max_score'] == 1)
            require(isinstance(q['public']['stem'], str) and isinstance(q['teaching']['explanation'], str))
            rules = q['grading']
            if q['public']['type'] == 'single_choice':
                options = q['public']['options']
                ids = [o['id'] for o in options]
                require(len(ids) >= 2 and len(set(ids)) == len(ids) and all(isinstance(o['text'], str) for o in options))
                require(rules['method'] == 'exact_option' and rules['correct_option_id'] in ids)
            else:
                require(q['public']['type'] == 'numeric' and rules['method'] == 'numeric_tolerance')
                require(rules['canonical_unit'] in rules['accepted_units'])
                for field in ('expected_value', 'absolute_tolerance', 'relative_tolerance'):
                    require(Decimal(rules[field]).is_finite())
                require(Decimal(rules['absolute_tolerance']) >= 0 and Decimal(rules['relative_tolerance']) >= 0)
            if q['status'] == 'approved':
                require(q['teaching']['source_status'] == 'verified' and q['teaching']['sources'])
                for source in q['teaching']['sources']:
                    require(re.fullmatch('[a-f0-9]{64}', source['doc_id']))
                    require(type(source['page']) is int and source['page'] > 0 and source['evidence'].strip())
        return bank
    except (ValueError, KeyError, TypeError, InvalidOperation) as exc:
        raise ValueError('题库结构、评分规则或来源无效') from exc


class LearningService:
    def __init__(self, db_path=None, bank_path=None, *, retriever=retrieve_by_doc_ids,
                 loader=load_by_doc_id, explain=lambda state: '', fault=lambda point: None):
        self.db_path = Path(db_path or ROOT / 'runtime' / 'learning' / 'learning.sqlite3')
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.bank = load_bank(bank_path or ROOT / 'question_bank.json')
        self.retriever, self.loader, self.fault = retriever, loader, fault
        self.locks, self.locks_guard = {}, threading.RLock()
        with self.db() as conn:
            conn.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS learning_tasks (
                    session_id TEXT PRIMARY KEY, initial_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS learning_submissions (
                    session_id TEXT NOT NULL, submission_id TEXT NOT NULL,
                    question_id TEXT NOT NULL, payload_hash TEXT NOT NULL,
                    answer_json TEXT NOT NULL, status TEXT NOT NULL,
                    response_json TEXT, created_at REAL NOT NULL,
                    PRIMARY KEY(session_id, submission_id), UNIQUE(session_id, question_id));
            ''')
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5)
        self.connection.execute('PRAGMA busy_timeout=5000')
        self.saver = SqliteSaver(self.connection)  # Saver internally serializes connection access.
        self.graph = build_graph(self.saver, self.prepare, grade, explain, fault)

    def close(self):
        self.connection.close()  # Called after request workers have stopped.

    @contextmanager
    def db(self):
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=5)
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        except sqlite3.OperationalError as exc:
            fail(503, 'STORAGE_BUSY', '学习记录暂时不可用，请稍后重试。', True)
        finally:
            if conn is not None:
                conn.close()

    @contextmanager
    def task_lock(self, session_id):
        if not isinstance(session_id, str) or not re.fullmatch('[a-f0-9]{32}', session_id):
            fail(400, 'INVALID_ARGUMENT', '任务ID格式不正确。')
        with self.db() as conn:
            if conn.execute('SELECT 1 FROM learning_tasks WHERE session_id=?', (session_id,)).fetchone() is None:
                fail(404, 'SESSION_NOT_FOUND', '学习任务不存在。')
        with self.locks_guard:
            lock = self.locks.setdefault(session_id, threading.RLock())
        if not lock.acquire(timeout=2):
            fail(503, 'SESSION_BUSY', '该任务正在处理，请稍后重试。', True)
        try:
            yield
        finally:
            lock.release()

    def config(self, session_id):
        return {'configurable': {'thread_id': session_id}, 'recursion_limit': 40}

    def prepare(self, state):
        if state['question_snapshots']:
            return {'phase': 'waiting_answer'}  # Frozen before task creation; never select again on replay.
        for doc_id in state['doc_ids']:
            self.loader(doc_id)
        context, sources = self.retriever(state['doc_ids'], state['goal'], [])
        if not sources:
            fail(422, 'INSUFFICIENT_EVIDENCE', '没有检索到足够相关的课程内容，请明确学习目标。')
        topic = 'circle' if any(t in state['goal'] for t in ('圆周', '向心', '法向', '角速度', '切向')) else 'particle' if any(t in state['goal'] for t in ('质点', '位移', '路程', '速度', '运动描述')) else None
        available = []
        for q in self.bank['questions']:
            if q['status'] != 'approved' or (topic and q['topic'] != topic):
                continue
            if not all(s['doc_id'] in state['doc_ids'] for s in q['teaching']['sources']):
                continue
            # Check frozen evidence against the actual read-only index, not a fabricated page.
            for source in q['teaching']['sources']:
                records, _ = self.loader(source['doc_id'])
                if not any(r['name'] == source['document_name'] and r['page'] == source['page'] and r['text'] == source['evidence'] for r in records):
                    fail(422, 'INSUFFICIENT_EVIDENCE', '题库来源与当前课件不一致，请核对课件版本。')
            available.append(q)
        if len(available) < 3:
            fail(422, 'INSUFFICIENT_QUESTIONS', '当前课件与目标下不足3道已审核题，请上传对应课件。')
        return {'question_snapshots': copy.deepcopy(available[:3]), 'source_context': context[:12000], 'phase': 'waiting_answer'}

    def start(self, body):
        goal, ids, minutes = body.get('goal'), body.get('docIds'), body.get('time_budget_minutes')
        if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 500 or type(minutes) is not int or not 1 <= minutes <= 180:
            fail(400, 'INVALID_ARGUMENT', '请输入学习目标及1至180分钟的时间预算。')
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not re.fullmatch('[a-fA-F0-9]{64}', i) for i in ids):
            fail(400, 'INVALID_ARGUMENT', '请先上传课件，docIds必须为有效文档指纹。')
        session_id = uuid.uuid4().hex
        state = {'schema_version': 1, 'session_id': session_id, 'goal': goal.strip(), 'time_budget_minutes': minutes,
                 'started_at': time.time(), 'doc_ids': sorted(set(i.lower() for i in ids)), 'bank_version': self.bank['bank_version'],
                 'question_snapshots': [], 'source_context': '', 'current_index': 0, 'pending_submission': None,
                 'attempts': {}, 'report': None, 'plan': None, 'phase': 'preparing', 'last_error': None}
        # Prepare once before task creation, so invalid goals do not leave an unusable task.
        state.update(self.prepare(state))
        with self.db() as conn:
            conn.execute('INSERT INTO learning_tasks VALUES (?,?)', (session_id, json.dumps(state, ensure_ascii=False)))
        with self.task_lock(session_id):
            self.graph.invoke(state, self.config(session_id), durability='sync')
            return self.view_state(self.graph.get_state(self.config(session_id)).values)

    def view_state(self, state):
        if not state or state.get('schema_version') != 1:
            fail(500, 'STATE_INCONSISTENT', '学习状态不一致，请联系维护者。')
        value = {'session_id': state['session_id'], 'phase': state['phase'], 'answered': len(state['attempts']),
                 'total': len(state['question_snapshots']), 'goal': state['goal']}
        if state['phase'] == 'waiting_answer':
            value['question'] = public_question(state['question_snapshots'][state['current_index']])
        if state['phase'] == 'completed':
            value.update(report=state['report'], plan=state['plan'])
        return value

    def get(self, session_id):
        with self.task_lock(session_id):
            return self.view_state(self.graph.get_state(self.config(session_id)).values)

    def _complete_submission(self, row):
        session_id, qid = row['session_id'], row['question_id']
        config = self.config(session_id)
        snapshot = self.graph.get_state(config)
        state = snapshot.values
        if not state:
            fail(500, 'STATE_INCONSISTENT', '任务检查点缺失，不能自动推进。')
        if qid not in state['attempts']:
            pending = state.get('pending_submission')
            if pending:
                if pending['submission_id'] != row['submission_id']:
                    fail(500, 'STATE_INCONSISTENT', '待处理提交与检查点不一致。')
                self.graph.invoke(None, config, durability='sync')
            elif any(t.interrupts for t in snapshot.tasks):
                if state['question_snapshots'][state['current_index']]['question_id'] != qid:
                    fail(500, 'STATE_INCONSISTENT', '提交与暂停题目不一致。')
                self.graph.invoke(Command(resume={'question_id': qid, 'submission_id': row['submission_id'],
                                                'answer': json.loads(row['answer_json'])}), config, durability='sync')
            elif snapshot.next:
                self.graph.invoke(None, config, durability='sync')
            else:
                fail(500, 'STATE_INCONSISTENT', '任务没有可恢复的步骤。')
        elif snapshot.next and not any(t.interrupts for t in snapshot.tasks):
            self.graph.invoke(None, config, durability='sync')
        state = self.graph.get_state(config).values
        attempt = state['attempts'].get(qid)
        if not attempt or attempt['submission_id'] != row['submission_id']:
            fail(500, 'STATE_INCONSISTENT', '无法确认本次提交的判分结果。')
        self.fault('after_graph')
        index = next(i for i, q in enumerate(state['question_snapshots']) if q['question_id'] == qid)
        # Reconstruct the original response, even if the task subsequently advanced.
        response = {'session_id': session_id, 'answered': index + 1, 'total': len(state['question_snapshots']),
                    'phase': 'completed' if index == len(state['question_snapshots']) - 1 else 'waiting_answer',
                    'feedback': {k: attempt[k] for k in ('correct', 'score', 'error_tag', 'explanation', 'sources')}}
        if response['phase'] == 'waiting_answer':
            response['question'] = public_question(state['question_snapshots'][index + 1])
        elif state['phase'] == 'completed':
            response.update(report=state['report'], plan=state['plan'])
        else:
            fail(503, 'RECOVERY_PENDING', '报告尚未完成，请使用原提交ID重试。', True)
        with self.db() as conn:
            conn.execute("UPDATE learning_submissions SET status='completed',response_json=? WHERE session_id=? AND submission_id=?",
                         (json.dumps(response, ensure_ascii=False), session_id, row['submission_id']))
        self.fault('after_receipt')
        return response

    def submit(self, body):
        session_id, submission_id, qid = body.get('session_id'), body.get('submission_id'), body.get('question_id')
        if not isinstance(submission_id, str) or not re.fullmatch('[A-Za-z0-9_-]{1,80}', submission_id) or not isinstance(qid, str):
            fail(400, 'INVALID_ARGUMENT', '提交ID或题目ID格式不正确。')
        with self.task_lock(session_id):
            config = self.config(session_id)
            state = self.graph.get_state(config).values
            if not state:
                fail(500, 'STATE_INCONSISTENT', '任务检查点缺失。')
            question = next((q for q in state['question_snapshots'] if q['question_id'] == qid), None)
            if question is None:
                fail(409, 'QUESTION_MISMATCH', '提交的题目不属于本任务。')
            answer = normalize_answer(question, body.get('answer'))
            digest = hashlib.sha256(json.dumps({'question_id': qid, 'answer': answer}, sort_keys=True).encode()).hexdigest()
            with self.db() as conn:
                same_id = conn.execute('SELECT * FROM learning_submissions WHERE session_id=? AND submission_id=?', (session_id, submission_id)).fetchone()
                same_question = conn.execute('SELECT * FROM learning_submissions WHERE session_id=? AND question_id=?', (session_id, qid)).fetchone()
            existing = same_id or same_question
            if existing:
                if existing['payload_hash'] != digest:
                    fail(409, 'IDEMPOTENCY_CONFLICT' if same_id else 'ANSWER_ALREADY_SUBMITTED', '该提交或题目已使用不同答案。')
                return json.loads(existing['response_json']) if existing['status'] == 'completed' else self._complete_submission(existing)
            # Settle any older accepted request before accepting the next one.
            with self.db() as conn:
                pending = conn.execute("SELECT * FROM learning_submissions WHERE session_id=? AND status='accepted'", (session_id,)).fetchone()
            if pending:
                self._complete_submission(pending)
                state = self.graph.get_state(config).values
            snapshot = self.graph.get_state(config)
            if state['phase'] != 'waiting_answer' or not any(t.interrupts for t in snapshot.tasks):
                fail(409, 'SESSION_NOT_WAITING', '任务当前未等待作答。')
            if state['question_snapshots'][state['current_index']]['question_id'] != qid:
                fail(409, 'QUESTION_MISMATCH', '提交的题目不是当前待答题目。')
            with self.db() as conn:
                conn.execute('INSERT INTO learning_submissions VALUES (?,?,?,?,?,?,NULL,?)',
                    (session_id, submission_id, qid, digest, json.dumps(answer), 'accepted', time.time()))
                row = conn.execute('SELECT * FROM learning_submissions WHERE session_id=? AND submission_id=?', (session_id, submission_id)).fetchone()
            self.fault('after_accept')
            return self._complete_submission(row)
