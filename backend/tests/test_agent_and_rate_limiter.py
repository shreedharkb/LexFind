from unittest.mock import MagicMock

from app.agents.graph import route_after_grader
from app.agents.nodes import retrieval_grader
from app.core.rate_limiter import RedisRateLimiter


def test_route_after_grader_allows_single_retry_then_degrades():
    assert route_after_grader({
        "retrieval_passed": True,
        "retrieval_attempts": 1,
        "intent": "corpus_search",
    }) == "recency_check"

    assert route_after_grader({
        "retrieval_passed": False,
        "retrieval_attempts": 1,
        "intent": "corpus_search",
    }) == "corpus_re_retrieval"

    assert route_after_grader({
        "retrieval_passed": False,
        "retrieval_attempts": 1,
        "intent": "document_chat",
    }) == "document_re_retrieval"

    assert route_after_grader({
        "retrieval_passed": False,
        "retrieval_attempts": 2,
        "intent": "corpus_search",
    }) == "graceful_degradation"


def test_retrieval_grader_fails_on_empty_chunks():
    result = retrieval_grader.retrieval_grader_node({
        "question": "Article 21",
        "retrieved_chunks": [],
    })

    assert result["retrieval_passed"] is False
    assert result["grader_reason"] == "no_coverage"


def test_retrieval_grader_fails_open_on_llm_error(monkeypatch):
    monkeypatch.setattr(retrieval_grader, "get_groq_client", MagicMock(side_effect=RuntimeError("timeout")))

    result = retrieval_grader.retrieval_grader_node({
        "question": "Article 21",
        "retrieved_chunks": [{"title": "Case A", "year": 2020, "chunk_text": "Right to life"}],
    })

    assert result["retrieval_passed"] is True
    assert result["grader_reason"] is None


def test_redis_rate_limiter_falls_back_to_memory_on_error():
    broken_redis = MagicMock()
    broken_redis.pipeline.side_effect = RuntimeError("connection lost")
    limiter = RedisRateLimiter(broken_redis)

    assert limiter.is_allowed("search:user-1", max_requests=2, window_seconds=60) is True
    assert limiter.is_allowed("search:user-1", max_requests=2, window_seconds=60) is True
    assert limiter.is_allowed("search:user-1", max_requests=2, window_seconds=60) is False
