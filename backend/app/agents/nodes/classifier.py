"""
IntentClassifier Node.
Validates legal context and routes the query appropriately.
"""
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from app.agents.state import LexFindState
from app.core.llm import get_groq_client

_dotenv_path = Path(__file__).resolve().parents[4] / ".env"
load_dotenv(dotenv_path=_dotenv_path, override=False)

logger = logging.getLogger(__name__)

_CLASSIFIER_SYSTEM_PROMPT = """\
You are a legal AI classifier for a legal case search system.
Analyse the user question and return a JSON object — nothing else.

Rules for intent:
- "general": pure legal knowledge question — no document/case search needed.
- "general_summary": user wants a summary of a specific case, statute, or legal concept by name.
- "document_chat": question is about a specific attached document. Use only if has_documents=true.
- "corpus_search": needs searching across multiple cases in the database.

is_legal must be false for: cooking, sports, weather, math, coding, or anything unrelated to law, legal procedures, courts, or legal concepts.\
"""

_CLASSIFIER_USER_TEMPLATE = """\
Question: {question}
Attached documents: {has_documents}

Return JSON:
{{
  "is_legal": true or false,
  "intent": "general" | "general_summary" | "document_chat" | "corpus_search",
  "reasoning": "one line explanation"
}}\
"""


def classifier_node(state: LexFindState) -> LexFindState:
    explicit_mode = (state.get("explicit_mode") or "auto").lower()
    question = state["question"]
    has_documents = bool(state.get("document_ids"))

    if explicit_mode == "document":
        return {**state, "is_legal": True, "intent": "document_chat"}

    if explicit_mode == "corpus":
        return {**state, "is_legal": True, "intent": "corpus_search"}

    # A session created by "Analyze" (or a session with an uploaded file) is
    # document-scoped.  Do not let a conversational message such as "I have
    # attached it" be classified as general chat: that route has no access to
    # session documents and incorrectly tells the user that no attachment is
    # available.
    if has_documents:
        return {**state, "is_legal": True, "intent": "document_chat"}

    try:
        client = get_groq_client()
        if not client: raise ValueError("Groq client not configured")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _CLASSIFIER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _CLASSIFIER_USER_TEMPLATE.format(
                        question=question,
                        has_documents=str(has_documents).lower(),
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            # gpt-oss spends max_tokens on hidden reasoning; without a low
            # reasoning effort and headroom the visible content comes back
            # empty and Groq's JSON validation fails.
            extra_body={"reasoning_effort": "low"},
            max_tokens=1024,
        )

        raw = response.choices[0].message.content or "{}"
        parsed = json.loads(raw)

        is_legal = bool(parsed.get("is_legal", True))
        intent = str(parsed.get("intent", "general"))
        
        if intent not in {"general", "general_summary", "document_chat", "corpus_search"}:
            intent = "general"

        if intent == "document_chat" and not has_documents:
            intent = "corpus_search"

        return {**state, "is_legal": is_legal, "intent": intent}

    except Exception as exc:
        logger.error("Classifier error: %s", exc)
        return {**state, "is_legal": True, "intent": "general", "error": f"Classifier failed: {exc}"}


def route_after_classifier(state: LexFindState) -> str:
    if not state.get("is_legal", True):
        return "blocked"
    intent = state.get("intent", "general")
    # Map to graph node names
    return intent if intent in {"general", "general_summary", "document_chat", "corpus_search", "blocked"} else "general"
