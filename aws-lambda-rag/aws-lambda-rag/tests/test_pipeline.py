import pytest

from rag_assistant import config


@pytest.mark.parametrize("question,doc", [
    ("What is the default Lambda timeout?", "lambda-timeouts"),
    ("How do I set environment variables?", "lambda-env-vars"),
    ("My function inside a VPC cannot reach the internet", "lambda-vpc"),
    ("API Gateway returns 502 malformed Lambda proxy response", "lambda-apigateway"),
])
def test_retrieval_finds_expected_document(pipeline, question, doc):
    assert doc in [h.doc_id for h in pipeline.retrieve(question)]


def test_in_domain_answer_has_sources_and_facts(pipeline):
    r = pipeline.ask("What is the maximum timeout for a Lambda function?")
    assert r.in_domain and r.sources and "900" in r.answer
    assert r.sources[0]["doc_id"] == "lambda-timeouts"


def test_code_question_returns_code_block(pipeline):
    r = pipeline.ask("Show me an example of the response format for API Gateway proxy integration")
    assert "statusCode" in r.answer


@pytest.mark.parametrize("q", ["What is the weather like today?", "recipe for chocolate cake"])
def test_out_of_domain_is_refused(pipeline, q):
    r = pipeline.ask(q)
    assert not r.in_domain and r.answer == config.NO_ANSWER and not r.sources


@pytest.mark.parametrize("q", ["", "   ", "\n\t"])
def test_empty_query_prompts_user(pipeline, q):
    r = pipeline.ask(q)
    assert not r.in_domain and "enter a question" in r.answer.lower()


def test_very_long_query_is_handled(pipeline):
    r = pipeline.ask("Why does my Lambda function time out? " * 500)
    assert r.truncated and r.answer


def test_special_characters_do_not_crash(pipeline):
    assert pipeline.ask("!!! ??? {{}} <script>alert(1)</script> 日本語").answer


def test_follow_up_uses_previous_question(pipeline):
    history = [{"role": "user", "content": "How do I reduce cold starts?"}, {"role": "assistant", "content": "..."}]
    r = pipeline.ask("What about provisioned concurrency?", history)
    assert "cold starts" in r.retrieval_query and r.in_domain


def test_latency_is_reported(pipeline):
    assert pipeline.ask("Where do I find Lambda logs?").timings_ms["total"] < 2000
