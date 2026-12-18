from datetime import date
import json

import pandas as pd
import pytest

from feedbackiq.analytics import Warehouse, Scope
from feedbackiq.ingest import prepare, build_db, clean_text
from feedbackiq.retrieval import Retriever, serialize_evidence
from feedbackiq.topics import tags
from feedbackiq.llm import (
    validate_result,
    generate,
    LLMFailure,
    format_report
)


@pytest.fixture()
def sample(tmp_path):
    pd.DataFrame([
        {
            "app_id": 1,
            "app_name": "Test app",
            "section": "Office"
        }
    ]).to_csv(tmp_path / "apps_info.csv", index=False)

    reviews = [
        [1, "Cannot login using my password", 1, "2024-01-02", 2],
        [1, "Notifications are slow and missing", 2, "2024-01-03", 1],
        [1, "Great calendar interface", 5, "2024-02-01", 0],
        [1, "Cannot login using my password", 1, "2024-01-02", 2],
        [1, "Invalid rating", 9, "2024-02-01", 0],
        [1, "Bad date", 1, "invalid", 0],
        [2, "Outside product", 1, "2024-01-01", 0],
        [1, "Old review", 1, "2023-01-01", 0],
    ]

    pd.DataFrame(
        reviews,
        columns=[
            "app_id",
            "review_text",
            "review_score",
            "review_date",
            "helpful_count"
        ]
    ).to_csv(tmp_path / "apps_reviews.csv", index=False)

    return tmp_path


@pytest.fixture()
def warehouse_fixture(sample):
    db = sample / "test.duckdb"

    audit = build_db(
        sample,
        db,
        app_ids=(1,),
        start="2024-01-01",
        end="2024-12-31"
    )

    return (
        Warehouse(db),
        Scope(
            (1,),
            date(2024, 1, 1),
            date(2024, 12, 31)
        ),
        audit
    )


def test_quality(sample):
    apps, rows, links, audit = prepare(
        sample,
        (1,),
        "2024-01-01",
        "2024-12-31"
    )

    assert len(rows) == 3
    assert audit["removed_duplicates"] == 1
    assert audit["invalid_dates_selected_apps"] == 1
    assert audit["invalid_rating_in_date_scope"] == 1
    assert rows.review_id.is_unique
    assert not set(links.review_id) - set(rows.review_id)


def test_redaction():
    redacted = clean_text(
        "Email person@example.com Call 123-456-7890 "
        "https://example.com 123456789"
    )

    assert "person@example.com" not in redacted
    assert "123-456-7890" not in redacted
    assert "https://" not in redacted
    assert "123456789" not in redacted


def test_multilabel():
    assert {
        "Login & access",
        "Reliability & performance"
    }.issubset(
        tags("Login is slow and crashes")
    )


def test_metrics(warehouse_fixture):
    w, s, a = warehouse_fixture

    m = w.metrics(s)

    assert m["reviews"] == 3
    assert m["negative"] == 2
    assert m["positive"] == 1
    assert m["negative_pct"] == 66.67
    assert m["avg_rating"] == 2.67

    assert w.monthly(s).reviews.sum() == 3
    assert w.by_product(s).reviews.sum() == 3


def test_scope_filters(warehouse_fixture):
    w, s, a = warehouse_fixture

    feb = Scope(
        (1,),
        date(2024, 2, 1),
        date(2024, 2, 28)
    )

    assert w.metrics(feb)["reviews"] == 1
    assert w.metrics(feb)["avg_rating"] == 5

    with pytest.raises(ValueError):
        Scope(
            (),
            date(2024, 2, 1),
            date(2024, 2, 28)
        )


def test_retrieval(warehouse_fixture):
    w, s, a = warehouse_fixture

    r = Retriever(w.corpus(s))

    found = r.search("login password", k=2)

    assert "login" in found.iloc[0].review_text
    assert found.relevance.iloc[0] > 0
    assert len(r.search("zxqzxqzxq")) == 0

    assert (
        r.search(
            "slow notification",
            negative_only=True
        ).rating <= 2
    ).all()


def test_representative_and_bounded(warehouse_fixture):
    w, s, a = warehouse_fixture

    r = Retriever(w.corpus(s))

    source = r.representative(
        w.topics(s).topic.tolist(),
        k=12
    )

    assert source.review_id.is_unique
    assert (source.rating <= 2).all()
    assert len(serialize_evidence(source)) <= 12


def valid_response(review_id):
    return {
        "status": "answered",
        "summary": "Users reported login problems.",
        "findings": [
            {
                "observation": "One review mentions login failure.",
                "review_ids": [review_id],
                "suggested_action": "Investigate login logs."
            }
        ],
        "limitations": [
            "Review text is self-reported."
        ]
    }


def test_reject_unknown_reference(warehouse_fixture):
    w, s, a = warehouse_fixture

    evidence = serialize_evidence(
        Retriever(w.corpus(s)).search("login")
    )

    with pytest.raises(
        LLMFailure,
        match="unknown review"
    ):
        validate_result(
            json.dumps(valid_response("made-up-id")),
            evidence
        )


def test_structure_validator_and_report(warehouse_fixture):
    w, s, a = warehouse_fixture

    evidence = serialize_evidence(
        Retriever(w.corpus(s)).search("login")
    )

    good = validate_result(
        json.dumps(valid_response(evidence[0]["id"])),
        evidence
    )

    assert good.findings[0].review_ids == [
        evidence[0]["id"]
    ]

    report = format_report(
        good,
        evidence,
        w.evidence_context(s),
        {
            "provider": "mock",
            "model": "test"
        },
        "login"
    )

    assert evidence[0]["id"] in report
    assert "Reviews: 3" in report

    with pytest.raises(LLMFailure):
        validate_result("{broken", evidence)


def test_insufficient_evidence_rejects_findings():
    payload = valid_response("x")
    payload["status"] = "insufficient_evidence"

    with pytest.raises(LLMFailure):
        validate_result(
            json.dumps(payload),
            [{"id": "x"}]
        )


def test_no_key(warehouse_fixture):
    w, s, a = warehouse_fixture

    with pytest.raises(
        LLMFailure,
        match="No API key"
    ):
        generate(
            "login",
            w.evidence_context(s),
            [],
            api_key=""
        )


def test_mocked_api_call(monkeypatch, warehouse_fixture):
    # Test the API integration without making a real API request.

    from types import SimpleNamespace
    import feedbackiq.llm as llm

    w, s, a = warehouse_fixture

    evidence = serialize_evidence(
        Retriever(w.corpus(s)).search("login")
    )

    calls = []
    closed = []

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0

            assert kwargs["base_url"].startswith(
                "https://api.groq.com"
            )

            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=self.create
                )
            )

        def create(self, **kwargs):
            calls.append(kwargs)

            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content=json.dumps(
                                valid_response(
                                    evidence[0]["id"]
                                )
                            ),
                            refusal=None
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=20,
                    completion_tokens=30
                )
            )

        def close(self):
            closed.append(True)

    monkeypatch.setattr(
        llm,
        "OpenAI",
        FakeClient
    )

    result, meta = generate(
        "login",
        w.evidence_context(s),
        evidence,
        api_key="fake",
        model="openai/gpt-oss-20b"
    )

    assert len(calls) == 1
    assert result.status == "answered"
    assert meta["prompt_tokens"] == 20
    assert meta["completion_tokens"] == 30
    assert meta["attempts"] == 1

    assert (
        calls[0]["response_format"]["type"]
        == "json_schema"
    )

    assert (
        calls[0]["response_format"]["json_schema"]["strict"]
        is True
    )

    assert calls[0]["reasoning_effort"] == "low"

    assert (
        evidence[0]["id"]
        in calls[0]["messages"][1]["content"]
    )

    assert closed == [True]


def test_targeted_question_does_not_add_unrelated_topics(
    warehouse_fixture
):
    w, s, a = warehouse_fixture

    r = Retriever(w.corpus(s))

    found = r.for_question(
        "Main complaints about login password",
        w.topics(s).topic.tolist()
    )

    assert len(found) == 1
    assert "login" in found.iloc[0].review_text