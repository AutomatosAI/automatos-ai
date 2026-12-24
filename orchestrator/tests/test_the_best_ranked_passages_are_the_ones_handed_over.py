"""The passages handed over are chosen by the last stage that ordered them: the reranker,
then the fusion of the two searches, then the vector search on its own.

They were chosen by ``similarity``, so the reranker's order was thrown away, and the best
match of the keyword search (whose ``similarity`` is a share of its own list's best, so
always 1.0) came first however it ranked. ``similarity`` itself stays the search's own
score: callers show it and hold it to a floor.

Pure tests: no database, no model, no network.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import modules.rag.owner_passages as owner_passages
from core.llm.rerank_manager import RerankResult
from modules.rag.fusion import reciprocal_rank_fuse
from modules.rag.service import RAGService

LONG_ENOUGH = " ".join(f"word{number}" for number in range(60))  # 50 words and more count in full


@pytest.fixture(autouse=True)
def _no_owners_leg(monkeypatch):
    """The owner's-passages step reads the database; these candidates have no owner's rule to keep."""
    monkeypatch.setattr(owner_passages.config, "RAG_OWNER_PASSAGES_RESERVED", 0)


def _candidate(name: str, similarity: float, content: str = LONG_ENOUGH, **scores) -> dict:
    return {"id": name, "content": f"{name} {content}", "source_file": f"{name}.md", "document_id": name,
            "similarity": similarity, "metadata": {"chunk_index": 0}, **scores}


def _choose(candidates: list, max_chunks: int = 2):
    rag = RAGService.__new__(RAGService)
    return asyncio.run(rag._optimize_with_context_optimizer("the question", candidates, max_chunks, 100_000, 0.3))


def _names(result) -> list:
    return [chunk["document_id"] for chunk in result.chunks]


def test_the_rerankers_order_decides_over_similarity():
    result = _choose([_candidate("answer", 0.51, rerank_score=0.98), _candidate("near", 0.70, rerank_score=0.40),
                      _candidate("alike", 0.93, rerank_score=0.05)])
    assert _names(result) == ["answer", "near"]


def test_the_fused_order_decides_when_nothing_was_reranked():
    dense = [_candidate("first", 0.71), _candidate("second", 0.69), _candidate("third", 0.68)]
    keyword = [_candidate("keyword-only", 1.0)]
    fused = reciprocal_rank_fuse([dense, keyword], weights=[0.7, 0.3])
    assert _names(_choose(fused, max_chunks=3)) == ["first", "second", "third"]


def _fused(*names: str, **contents: str) -> list:
    """The candidates of a vector search fused with a keyword search that found something else."""
    dense = [_candidate(name, 0.7, content=contents.get(name, LONG_ENOUGH)) for name in names]
    return reciprocal_rank_fuse([dense, [_candidate("keyword-only", 1.0)]], weights=[0.7, 0.3])


def test_a_short_passage_the_fusion_put_first_is_not_lost_behind_long_ones():
    fused = _fused("short", *(f"long{number:02d}" for number in range(20)), short="SKU-409 costs nine pounds a kilo")
    assert "short" in _names(_choose(fused, max_chunks=5))


def test_the_best_documents_second_passage_outranks_other_documents_far_down_the_fusion():
    fused = _fused("best", "beside", *(f"other{number:02d}" for number in range(20)))
    same_source = [{**candidate, "source_file": "best.md"} if candidate["id"] == "beside" else candidate
                   for candidate in fused]
    assert _names(_choose(same_source, max_chunks=5)) == ["best", "other00", "other01", "other02", "other03"]
    assert "beside" in _names(_choose(same_source, max_chunks=7))


def test_a_penalised_document_stays_behind_a_short_passage_in_the_fusion(monkeypatch):
    rag = RAGService.__new__(RAGService)
    monkeypatch.setattr("config.config.RAG_FEEDBACK_PENALTY_FACTOR", 0.5)
    rag._negative_feedback_doc_ids = lambda workspace_id: {"unhelpful"}
    fused = _fused("unhelpful", "short", short="SKU-409 costs nine pounds a kilo")
    assert _names(_choose(rag._apply_feedback_penalty(fused, "ws"))) == ["short", "unhelpful"]


@pytest.mark.parametrize("answer", [[RerankResult(index=place, relevance_score=0.0) for place in range(3)], []])
def test_a_rerank_that_failed_leaves_the_search_scores_in_charge(monkeypatch, answer):
    manager = NS(is_available=lambda: True, rerank=AsyncMock(return_value=answer))
    monkeypatch.setattr("core.llm.rerank_manager.get_rerank_manager", lambda: manager)
    same_source = [{**_candidate(name, score), "source_file": "a.md"} for name, score in (("a1", 0.90), ("a2", 0.88))]
    candidates = [*same_source, _candidate("b1", 0.80)]

    kept = asyncio.run(RAGService.__new__(RAGService)._rerank_candidates("the question", candidates))

    assert kept == candidates
    assert _names(_choose(kept)) == ["a1", "b1"]


def test_equal_scores_are_handed_over_in_one_order_however_they_arrived():
    first, second = _candidate("b", 0.7), _candidate("a", 0.7)
    assert _names(_choose([first, second])) == _names(_choose([second, first])) == ["a", "b"]


def test_similarity_decides_when_the_vector_search_is_the_only_stage():
    assert _names(_choose([_candidate("low", 0.55), _candidate("high", 0.90)])) == ["high", "low"]


def test_similarity_stays_the_searchs_own_score():
    result = _choose([_candidate("answer", 0.51, rerank_score=0.98), _candidate("alike", 0.93, rerank_score=0.05)])
    assert [chunk["similarity"] for chunk in result.chunks] == [0.51, 0.93]
    assert [source["score"] for source in result.sources_map] == [0.51, 0.93]


def test_a_second_passage_of_one_source_gives_way_to_another_source():
    def passage(name: str, source: str, score: float) -> dict:
        return {**_candidate(name, 0.6, rerank_score=score), "source_file": source}

    result = _choose([passage("a1", "a.md", 0.90), passage("a2", "a.md", 0.88), passage("b1", "b.md", 0.80)])
    assert _names(result) == ["a1", "b1"]


def test_a_drawing_gives_way_to_text_it_barely_outranks():
    drawing = {**_candidate("drawing", 0.6, rerank_score=0.90), "content": "│─┌└┐┘├┤" * 20}
    assert _names(_choose([drawing, _candidate("text", 0.6, rerank_score=0.85)])) == ["text", "drawing"]


def test_a_penalised_document_drops_in_the_order_the_reranker_gave(monkeypatch):
    rag = RAGService.__new__(RAGService)
    monkeypatch.setattr("config.config.RAG_FEEDBACK_PENALTY_FACTOR", 0.5)
    rag._negative_feedback_doc_ids = lambda workspace_id: {"first"}
    candidates = [_candidate("first", 0.5, rerank_score=0.9), _candidate("second", 0.6, rerank_score=0.8),
                  _candidate("third", 0.99, rerank_score=0.1)]
    ordered = rag._apply_feedback_penalty(candidates, "ws")
    assert [candidate["id"] for candidate in ordered] == ["second", "first", "third"]
