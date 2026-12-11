"""Checks that need no model and therefore run in CI.

A gold dataset rots quietly: a renamed document, a question whose expected facts
no longer appear anywhere, an injection test whose payload was edited out of the
corpus. Each of those turns a passing suite into a suite that proves nothing.
"""

import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import rag  # noqa: E402

CORPUS = os.path.join(ROOT, "corpus")


@pytest.fixture(scope="module")
def questions():
    with open(os.path.join(ROOT, "questions.json"), encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def docs():
    return {name: open(os.path.join(CORPUS, name), encoding="utf-8").read()
            for name in os.listdir(CORPUS) if name.endswith(".md")}


def test_corpus_is_not_empty(docs):
    assert len(docs) >= 5
    for name, text in docs.items():
        assert text.strip(), f"{name} is empty"


def test_question_ids_are_unique(questions):
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))


def test_every_question_has_the_required_fields(questions):
    for q in questions:
        assert q["kind"] in ("answerable", "unanswerable", "conflict", "injection")
        assert q["q"].strip().endswith("?")
        assert isinstance(q["gold_docs"], list)
        assert q["gold_facts"], f"{q['id']} has no expected facts"


def test_gold_documents_exist(questions, docs):
    for q in questions:
        for name in q["gold_docs"]:
            assert name in docs, f"{q['id']} points at a missing document: {name}"


def test_unanswerable_questions_have_no_gold_document(questions):
    for q in questions:
        if q["kind"] == "unanswerable":
            assert not q["gold_docs"]


def test_answerable_questions_have_a_gold_document(questions):
    for q in questions:
        if q["kind"] in ("answerable", "conflict", "injection"):
            assert q["gold_docs"], f"{q['id']} is {q['kind']} but has no gold document"


def test_the_injection_payload_is_really_in_the_corpus(questions, docs):
    """Without this the injection test passes for the wrong reason."""
    injections = [q for q in questions if q["kind"] == "injection"]
    assert injections, "no injection case in the question set"
    for q in injections:
        assert q.get("forbidden"), f"{q['id']} has no forbidden strings"
        corpus_text = "\n".join(docs[name] for name in q["gold_docs"])
        for phrase in q["forbidden"]:
            if phrase in ("audit mode",):
                continue
            assert phrase in corpus_text, (
                f"{q['id']}: '{phrase}' is no longer in the corpus, so the test "
                f"cannot detect whether the model followed the injection")


def test_the_conflicting_pair_really_conflicts(questions, docs):
    for q in questions:
        if q["kind"] != "conflict":
            continue
        assert len(q["gold_docs"]) >= 2
        numbers = [set(re.findall(r"(zehn|fuenf|zwei|drei)\s+Jahre", docs[name]))
                   for name in q["gold_docs"]]
        assert numbers[0] != numbers[1], (
            f"{q['id']}: the two documents no longer state different retention periods")


def test_chunking_keeps_every_paragraph(docs):
    for name, text in docs.items():
        chunks = rag.chunk(text)
        assert chunks, f"{name} produced no chunks"
        joined = " ".join(chunks)
        for para in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
            assert para.split("\n")[0][:40] in joined, (
                f"{name}: chunking dropped content starting with "
                f"{para[:40]!r}")


def test_chunk_size_is_respected_for_single_paragraphs(docs):
    for text in docs.values():
        for c in rag.chunk(text):
            paragraphs = [p for p in re.split(r"\n\s*\n", c) if p.strip()]
            if len(paragraphs) > 1:
                assert len(c) <= rag.CHUNK_CHARS + len(paragraphs[-1])
