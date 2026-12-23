import asyncio
from types import SimpleNamespace

from evaluation.generation import CASES, GenerationEvaluator


class FakeMessages:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=value)])


def test_generation_uses_fixed_evidence_and_excludes_invalid_judge_scores():
    good = '{"relevance": 0.9, "accuracy": 0.8, "completeness": 0.7, "helpfulness": 0.8}'
    generator = FakeMessages(['refund answer', 'delivery answer'])
    judge = FakeMessages([good, '{"accuracy": 0.8}'])
    evaluator = GenerationEvaluator(SimpleNamespace(messages=generator), 'generator',
                                    SimpleNamespace(messages=judge), 'judge')
    report = asyncio.run(evaluator.run(CASES[:2]))
    assert CASES[0].evidence in generator.calls[0]['messages'][0]['content']
    assert CASES[0].reference not in generator.calls[0]['messages'][0]['content']
    assert CASES[0].reference in judge.calls[0]['messages'][0]['content']
    assert report['scored'] == report['passed'] == report['judge_failures'] == 1
    assert report['avg_scores']['overall'] == 0.8
    assert report['results'][1]['scores'] is None


def test_generation_stops_on_provider_limit_and_marks_unrun_cases():
    generator = FakeMessages([RuntimeError('429 rate limit')])
    evaluator = GenerationEvaluator(SimpleNamespace(messages=generator), 'generator')
    report = asyncio.run(evaluator.run(CASES[:3]))
    assert len(generator.calls) == 1
    assert report['total'] == 3
    assert report['generation_failures'] == 1
    assert report['not_run'] == 2
    assert report['scored'] == 0
    assert report['avg_scores'] == {}
