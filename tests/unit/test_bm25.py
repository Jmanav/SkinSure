"""Tests for the BM25 keyword search component of the hybrid retriever."""
from src.rag.retriever import BM25, reciprocal_rank_fusion


class TestBM25:
    def test_empty_index_returns_nothing(self):
        bm25 = BM25()
        assert bm25.search("eczema") == []

    def test_exact_match_ranks_first(self):
        bm25 = BM25()
        bm25.index("doc1", "eczema treatment guidelines")
        bm25.index("doc2", "tinea fungal infection")
        results = bm25.search("eczema")
        assert results[0][0] == "doc1"

    def test_multiple_query_terms(self):
        bm25 = BM25()
        bm25.index("doc1", "eczema treatment guidelines for skin care")
        bm25.index("doc2", "eczema affects the skin causing itchy patches")
        bm25.index("doc3", "melanoma is a skin cancer")
        results = bm25.search("eczema skin treatment")
        assert results[0][0] == "doc1"

    def test_top_k_limits_results(self):
        bm25 = BM25()
        for i in range(10):
            bm25.index(f"doc{i}", f"eczema document number {i}")
        results = bm25.search("eczema", top_k=3)
        assert len(results) == 3

    def test_no_match_returns_empty(self):
        bm25 = BM25()
        bm25.index("doc1", "melanoma skin cancer")
        assert bm25.search("hypertension") == []

    def test_case_insensitive(self):
        bm25 = BM25()
        bm25.index("doc1", "Eczema Treatment Guidelines")
        results = bm25.search("eczema treatment")
        assert len(results) == 1


class TestReciprocalRankFusion:
    def test_single_list(self):
        ranked = [("a", 0.9), ("b", 0.7), ("c", 0.5)]
        fused = reciprocal_rank_fusion(ranked)
        ids = [doc_id for doc_id, _ in fused]
        assert ids == ["a", "b", "c"]

    def test_two_lists_overlap(self):
        list1 = [("a", 0.9), ("b", 0.7)]
        list2 = [("b", 0.8), ("a", 0.6)]
        fused = reciprocal_rank_fusion(list1, list2)
        ids = [doc_id for doc_id, _ in fused]
        assert set(ids) == {"a", "b"}

    def test_disjoint_lists(self):
        list1 = [("a", 0.9)]
        list2 = [("b", 0.8)]
        fused = reciprocal_rank_fusion(list1, list2)
        ids = [doc_id for doc_id, _ in fused]
        assert set(ids) == {"a", "b"}

    def test_empty_lists(self):
        assert reciprocal_rank_fusion([], []) == []

    def test_consensus_rank_beats_single_high(self):
        list1 = [("x", 1.0), ("consensus", 0.5)]
        list2 = [("y", 1.0), ("consensus", 0.5)]
        list3 = [("z", 1.0), ("consensus", 0.5)]
        fused = reciprocal_rank_fusion(list1, list2, list3)
        ids = [doc_id for doc_id, _ in fused]
        assert ids[0] == "consensus"
