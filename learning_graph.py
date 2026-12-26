"""Learning nodes: deterministic grading, one interrupt per question, durable state."""
import copy
import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt


class LearningState(TypedDict):
    schema_version: int
    session_id: str
    goal: str
    time_budget_minutes: int
    started_at: float
    doc_ids: list[str]
    bank_version: str
    question_snapshots: list[dict]
    source_context: str
    current_index: int
    pending_submission: dict | None
    attempts: dict[str, dict]
    report: dict | None
    plan: dict | None
    phase: str
    last_error: str | None


def public_question(question):
    # Explicit whitelist, never export the private snapshot or graph state.
    public = question['public']
    result = {'question_id': question['question_id'], 'type': public['type'], 'stem': public['stem']}
    if public['type'] == 'single_choice':
        result['options'] = [{'id': o['id'], 'text': o['text']} for o in public['options']]
    else:
        result['answer_format'] = dict(public['answer_format'])
    return result


def public_sources(question):
    return [{k: source[k] for k in ('doc_id', 'document_name', 'page')}
            for source in question['teaching']['sources']]


def build_graph(saver, prepare, grade, explain, fault=lambda point: None):
    def wait_answer(state):
        if state['attempts']:
            fault('after_grade_checkpoint')
        question = state['question_snapshots'][state['current_index']]
        submission = interrupt(public_question(question))
        # All validation occurs at the service boundary before Command(resume=...).
        return {'pending_submission': submission}

    def grade_and_record(state):
        fault('before_grade')
        submission = state['pending_submission']
        question = state['question_snapshots'][state['current_index']]
        if submission['question_id'] != question['question_id']:
            raise RuntimeError('Submission and current question differ')
        attempts = dict(state['attempts'])
        attempts[question['question_id']] = dict(grade(question, submission['answer']),
            submission_id=submission['submission_id'], answer=submission['answer'])
        next_index = state['current_index'] + 1
        return {'attempts': attempts, 'current_index': next_index, 'pending_submission': None,
                'phase': 'reporting' if next_index == len(state['question_snapshots']) else 'waiting_answer'}

    def build_report(state):
        fault('after_grade_checkpoint')
        knowledge = {}
        for question in state['question_snapshots']:
            result = state['attempts'][question['question_id']]
            for name in question['knowledge_ids']:
                item = knowledge.setdefault(name, {'attempted': 0, 'correct': 0})
                item['attempted'] += 1
                item['correct'] += int(result['correct'])
        for item in knowledge.values():
            item['assessment'] = '样本不足，建议复测' if item['attempted'] < 2 else '仅代表本次作答表现'
        return {'report': {'title': '本次小测报告', 'total_score': sum(a['score'] for a in state['attempts'].values()),
            'max_score': sum(q['max_score'] for q in state['question_snapshots']),
            'answered': len(state['attempts']), 'knowledge': knowledge,
            'items': [{'question_id': q['question_id'], 'stem': q['public']['stem'],
                       'answer': state['attempts'][q['question_id']]['answer'],
                       **{k: state['attempts'][q['question_id']][k] for k in
                          ('score', 'correct', 'error_tag', 'explanation', 'sources')}}
                      for q in state['question_snapshots']],
            'note': '正确率不等于掌握概率；未测试的知识点不作判断。'}}

    def build_plan(state):
        questions = sorted(state['question_snapshots'], key=lambda q: state['attempts'][q['question_id']]['correct'])
        remaining = max(0, state['time_budget_minutes'] - int(max(0, time.time() - state['started_at']) // 60))
        count = min(len(questions), remaining)
        steps = []
        for i, question in enumerate(questions[:count]):
            steps.append({'minutes': remaining // count + int(i < remaining % count),
                'knowledge_ids': question['knowledge_ids'], 'action': '复习概念并完成一道同类题',
                'sources': public_sources(question)})
        summary = '优先复习错题对应知识点，再完成同类练习。' if steps else '本次时间预算已用完，请另安排复习时间。'
        mode = 'template'
        try:
            text = explain(copy.deepcopy(state))
            if isinstance(text, str) and text.strip():
                summary, mode = text.strip()[:1500], 'model'
        except Exception:
            pass  # Model failure must not discard deterministic grades or the report.
        return {'plan': {'remaining_minutes': remaining, 'steps': steps, 'summary': summary, 'mode': mode},
                'phase': 'completed'}

    graph = StateGraph(LearningState)
    for name, node in [('prepare', prepare), ('wait_answer', wait_answer),
                       ('grade_and_record', grade_and_record), ('build_report', build_report), ('build_plan', build_plan)]:
        graph.add_node(name, node)
    graph.add_edge(START, 'prepare')
    graph.add_edge('prepare', 'wait_answer')
    graph.add_edge('wait_answer', 'grade_and_record')
    graph.add_conditional_edges('grade_and_record', lambda s: 'build_report' if s['phase'] == 'reporting' else 'wait_answer')
    graph.add_edge('build_report', 'build_plan')
    graph.add_edge('build_plan', END)
    return graph.compile(checkpointer=saver)
