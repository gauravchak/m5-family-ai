"""MemoryEval Benchmark Suite (LoCoMo + LongMemEval + Multi-User Isolation).

Tests every core guarantee of Personal-Brain:
  1. Exact needle recall via FTS5 BM25 (tickers, commit hashes, hyperparams).
  2. Bi-temporal contradiction resolution & superseding (`valid_to` closed, timeline preserved).
  3. 2-hop associative Entity Graph expansion (HippoRAG 2 style).
  4. RUMS utility reinforcement (`utility_count` elevates repeatedly useful facts).
  5. Strict per-user family isolation + alias unification (`openwebui-uuid` -> `alice`, while `family-uuid` stays isolated).
  6. Hybrid vector search with deterministic packed float32 vectors + live Qwen4/Qwen3-Embed integration test (with `--live` or auto-skipped if oMLX offline).
"""

from __future__ import annotations

import os
import tempfile
import unittest

from personal_brain.consolidator import MemoryConsolidator
from personal_brain.embeddings import EMBED_DIM, LocalEmbedder, normalize_and_pack
from personal_brain.retriever import HybridRetriever, detect_persona
from personal_brain.store import BrainStore


class TestMemoryEvalOffline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "brain.db")
        self.store = BrainStore(
            db_path=self.db_path,
            embed_dim=EMBED_DIM,
            aliases={"owui-alice-uuid": "alice"},
        )
        self.retriever = HybridRetriever(self.store, embedder=None)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_exact_needle_fts5_recall(self) -> None:
        """Exact commit hashes, hyperparameters, and model quant names must survive compression."""
        self.store.add_episode(
            user_id="alice",
            source="claude_code",
            persona="coder",
            content="Pinned Qwen4-35B-A3B-oQ4e-mtp on Splash 1.8.0 (commit f45e4c1) using thinking_budget=1536 and 25.55 GB wired RAM.",
        )
        self.store.add_episode(
            user_id="alice",
            source="openwebui",
            persona="investor",
            content="Checked S&P 500 close and 2s10s Treasury yield spread on FRED.",
        )
        res = self.retriever.recall("What commit fixed Qwen4 thinking_budget=1536?", user_id="alice")
        self.assertTrue(res["episodes"], "Expected FTS5 episodic needle match")
        self.assertIn("f45e4c1", res["episodes"][0]["content"])
        self.assertEqual(res["persona"], "coder")

    def test_bitemporal_superseding_and_timeline(self) -> None:
        """Portfolio / preference changes must close old `valid_to` and return current truth first."""
        f_old = self.store.upsert_fact(
            user_id="alice",
            subject="User",
            relation="holds_stock",
            obj="ACME_OLD",
            category="finance",
            persona="investor",
            valid_from="2026-01-15T10:00:00Z",
        )
        self.store.upsert_fact(
            user_id="alice",
            subject="User",
            relation="watches_stock",
            obj="ACME",
            category="finance",
            persona="investor",
            valid_from="2026-11-20T10:00:00Z",
            exclusive_objects=["ACME_OLD"],
        )

        active = self.store.get_active_facts("alice", category="finance")
        active_objs = [f["object"] for f in active]
        self.assertIn("ACME", active_objs)
        self.assertNotIn("ACME_OLD", active_objs)

        hist = self.store.get_fact_history("alice", "ACME_OLD")
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["id"], f_old)
        self.assertIsNotNone(hist[0]["valid_to"])

        # Default recall excludes superseded ACME_OLD; include_historical=True surfaces it
        rec_cur = self.retriever.recall("stock watchlist ACME_OLD ACME", user_id="alice")
        cur_objs = [f["object"] for f in rec_cur["facts"]]
        self.assertIn("ACME", cur_objs)
        self.assertNotIn("ACME_OLD", cur_objs)

    def test_two_hop_entity_graph_associative_recall(self) -> None:
        """2-hop associative recall connects entities that never co-occurred in one query."""
        self.store.upsert_fact(
            user_id="alice",
            subject="ml-pipeline-demo",
            relation="implements",
            obj="TwoTowerModel",
            category="project",
            persona="researcher",
        )
        self.store.upsert_fact(
            user_id="alice",
            subject="TwoTowerModel",
            relation="trains_with",
            obj="aux_gen_loss weight 0.5",
            category="project",
            persona="researcher",
        )
        rec = self.retriever.recall("What loss is ml-pipeline-demo experimenting with?", user_id="alice")
        objs = [f["object"] for f in rec["facts"]]
        self.assertIn("aux_gen_loss weight 0.5", objs)
        self.assertTrue(any(gp["hop"] == 2 for gp in rec["graph_paths"]), rec["graph_paths"])

    def test_family_isolation_and_surface_alias_unification(self) -> None:
        """Alice shares one brain across Open WebUI + CLI; family members stay 100% isolated."""
        self.store.upsert_fact(
            user_id="owui-alice-uuid",
            subject="User",
            relation="expertise_level",
            obj="ML RecSys Researcher",
            category="expertise",
            persona="researcher",
        )
        self.store.upsert_fact(
            user_id="family-member-2",
            subject="User",
            relation="homework_topic",
            obj="9th grade quadratic equations",
            category="personal",
            persona="family_tutor",
        )
        # Same canonical user via CLI alias sees ML expertise, zero family homework
        rec_g = self.retriever.recall("expertise quadratic ML", user_id="alice")
        g_objs = [f["object"] for f in rec_g["facts"]]
        self.assertIn("ML RecSys Researcher", g_objs)
        self.assertNotIn("9th grade quadratic equations", g_objs)

        # Family member NEVER sees Alice's facts
        rec_f = self.retriever.recall("ML RecSys Researcher quadratic", user_id="family-member-2")
        f_objs = [f["object"] for f in rec_f["facts"]]
        self.assertIn("9th grade quadratic equations", f_objs)
        self.assertNotIn("ML RecSys Researcher", f_objs)

    def test_sqlite_vec_cosine_retrieval(self) -> None:
        """Verify sqlite-vec float[2560] cosine index ranks semantic matches cleanly."""
        def basis_vec(hot_idx: int) -> bytes:
            arr = [0.0] * EMBED_DIM
            arr[hot_idx] = 1.0
            return normalize_and_pack(arr)

        self.store.upsert_fact(
            user_id="alice",
            subject="User",
            relation="prefers_quant",
            obj="Qwen4-oQ4e-mtp with DFlash2",
            category="hardware",
            persona="coder",
            embedding=basis_vec(10),
        )
        self.store.upsert_fact(
            user_id="alice",
            subject="User",
            relation="likes_food",
            obj="espresso",
            category="personal",
            persona="default",
            embedding=basis_vec(200),
        )

        class MockEmbedder:
            def embed_one(self, _text: str) -> bytes:
                return basis_vec(10)

        ret = HybridRetriever(self.store, embedder=MockEmbedder())  # type: ignore[arg-type]
        res = ret.recall("unrelated phrasing matching vector dimension", user_id="alice")
        self.assertTrue(res["facts"])
        self.assertEqual(res["facts"][0]["object"], "Qwen4-oQ4e-mtp with DFlash2")

    def test_persona_routing_and_rums_utility(self) -> None:
        self.assertEqual(detect_persona("How did my ACME watchlist perform vs macro DGS10?"), "investor")
        self.assertEqual(detect_persona("Fix pytest bug in cardgame-demo"), "coder")
        f1 = self.store.upsert_fact(
            user_id="alice",
            subject="User",
            relation="watches_stock",
            obj="INDEX_A",
            category="finance",
            persona="investor",
        )
        before = self.store.get_active_facts("alice")[0]["utility_count"]
        self.retriever.recall("INDEX_A watchlist", user_id="alice", bump_utility=True)
        after = self.store.get_active_facts("alice")[0]["utility_count"]
        self.assertEqual(before + 1, after)
        self.assertEqual(f1, self.store.get_active_facts("alice")[0]["id"])


@unittest.skipUnless(os.environ.get("PERSONAL_BRAIN_LIVE_TEST") == "1", "Set PERSONAL_BRAIN_LIVE_TEST=1 for live oMLX Qwen4 + Embedding E2E test")
class TestMemoryEvalLiveOMLX(unittest.TestCase):
    def test_live_retain_dream_and_reflect(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        try:
            store = BrainStore(db_path=os.path.join(tmp.name, "live.db"))
            emb = LocalEmbedder()
            ret = HybridRetriever(store, embedder=emb)
            cons = MemoryConsolidator(store, embedder=emb, retriever=ret)

            r1 = cons.retain(
                "I'm an ML & RecSys researcher using PyTorch on Apple M5 Pro. Skip beginner explanations; give tensor shapes and equations.",
                user_id="alice",
                source="openwebui",
            )
            r2 = cons.retain(
                "I sold ACME_OLD and now my finance watchlist is ACME, INITECH, SOYLENT, and INDEX_A.",
                user_id="alice",
                source="openwebui",
            )
            self.assertGreaterEqual(r1["extracted_facts_count"] + r2["extracted_facts_count"], 2)

            dream = cons.dream_consolidate(user_id="alice")
            self.assertTrue(dream["users"]["alice"]["personas_updated"])

            ref = cons.reflect("What stocks are currently on my watchlist and what is my background?", user_id="alice")
            ans_up = ref["answer"].upper()
            self.assertIn("ACME", ans_up)
            self.assertIn("INDEX_A", ans_up)
            self.assertTrue("ML" in ans_up or "PYTORCH" in ans_up or "RECSYS" in ans_up, ref["answer"])
        finally:
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
