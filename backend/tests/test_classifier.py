from types import SimpleNamespace
from unittest.mock import MagicMock

from app.agents.nodes import classifier


def test_attached_document_session_routes_to_document_chat(monkeypatch):
    """An Analyze session must not send attachment messages to general chat."""
    groq_client = MagicMock()
    monkeypatch.setattr(classifier, "get_groq_client", groq_client)

    result = classifier.classifier_node({
        "question": "I have attached the case",
        "explicit_mode": "auto",
        "document_ids": ["00000000-0000-0000-0000-000000000001"],
    })

    assert result["is_legal"] is True
    assert result["intent"] == "document_chat"
    groq_client.assert_not_called()


def test_explicit_mode_skips_llm(monkeypatch):
    groq_client = MagicMock()
    monkeypatch.setattr(classifier, "get_groq_client", groq_client)

    result = classifier.classifier_node({
        "question": "privacy rights",
        "explicit_mode": "corpus",
        "document_ids": [],
    })

    assert result["is_legal"] is True
    assert result["intent"] == "corpus_search"
    assert classifier.route_after_classifier(result) == "corpus_search"
    groq_client.assert_not_called()


def test_non_legal_query_routes_to_blocked(monkeypatch):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"is_legal": false, "intent": "general"}'))]
    )
    monkeypatch.setattr(classifier, "get_groq_client", lambda: mock_client)

    result = classifier.classifier_node({
        "question": "Who won the cricket match?",
        "explicit_mode": "auto",
        "document_ids": [],
    })

    assert result["is_legal"] is False
    assert classifier.route_after_classifier(result) == "blocked"


def test_classifier_fails_open_on_llm_error(monkeypatch):
    monkeypatch.setattr(classifier, "get_groq_client", MagicMock(side_effect=RuntimeError("Groq down")))

    result = classifier.classifier_node({
        "question": "What is Article 21?",
        "explicit_mode": "auto",
        "document_ids": [],
    })

    assert result["is_legal"] is True
    assert result["intent"] == "general"
    assert "Classifier failed" in result["error"]
