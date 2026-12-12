import json
from types import SimpleNamespace

import pytest

from agents.config import AgentConfig
from agents.goal_contract import GoalContract
from agents.defns import ORCHESTRATOR
from agents.session import Session


def text_response(text, stop_reason='end_turn'):
    return SimpleNamespace(content=[SimpleNamespace(type='text', text=text)], stop_reason=stop_reason)


def run_question(monkeypatch, question, critique, *, stop_reason='end_turn'):
    session = Session(config=AgentConfig(api_key='test-key'))
    roles = []
    draft = 'Power ratio exceeds the threshold if the output exceeds one watt.'
    def api(self, agent, kwargs, started, compaction):
        roles.append(agent.name)
        if agent is ORCHESTRATOR:
            return text_response(draft)
        assert not agent.functions and not kwargs.get('tools')
        assert kwargs['system'] == agent.instructions
        assert self is not session
        assert json.loads(self.messages[-1]['content']) == {'question': question, 'draft': draft}
        return text_response(critique, stop_reason)
    monkeypatch.setattr(Session, '_send_model_request', api)
    session.messages = [{'role':'user','content':question}]
    session.goal_contract = GoalContract.from_user_message(question)
    session.goal_contract.execution_mode = 'read_only'
    session.context['scientific_review_question'] = question
    return session, roles, session._execute_loop_body(ORCHESTRATOR, max_rounds=2)


def test_ratio_threshold_is_read_again_before_delivery(monkeypatch):
    correction = 'Test both powers in the same state. At output 2 W, inputs 1 W and 10 W give opposite threshold outcomes.'
    session, roles, answer = run_question(monkeypatch, 'Can a counterexample refute this power-ratio bound?', correction)
    assert roles == ['lead-orchestrator', 'scientific-critic']
    assert correction in answer and session.task_complete


def test_truncated_critique_does_not_publish_the_draft(monkeypatch):
    session, roles, answer = run_question(monkeypatch, '如何证伪测量假设？', 'partial', stop_reason='max_tokens')
    assert roles[-1] == 'scientific-critic'
    assert 'Power ratio' not in answer and '未完成' in answer and not session.task_complete


def test_simple_unit_question_avoids_extra_call(monkeypatch):
    _, roles, _ = run_question(monkeypatch, 'How many mV is one volt?', '')
    assert roles == ['lead-orchestrator']


@pytest.mark.parametrize('question', ['只需列出数据，不需要给出反例。', 'Give the result. No need for a counterexample.'])
def test_declined_check_does_not_delay_delivery(monkeypatch, question):
    _, roles, _ = run_question(monkeypatch, question, '')
    assert roles == ['lead-orchestrator']
