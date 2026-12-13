"""Hybrid 3-Signal RRF Retriever: FTS5 BM25 + sqlite-vec Cosine + 2-Hop Entity Graph.

Combines:
  1. FTS5 BM25 (preserves exact tickers, filenames, commit hashes, hyperparams)
  2. `sqlite-vec` cosine search over Qwen3-Embedding-4B (2560-dim) vectors
  3. HippoRAG-inspired 2-hop associative entity graph expansion (`graph_edges`)
Merged with Reciprocal Rank Fusion (RRF), strict `user_id` isolation,
bi-temporal validity (`valid_to IS NULL`), and RUMS `utility_count` reinforcement.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Any

from personal_brain.embeddings import LocalEmbedder
from personal_brain.store import BrainStore

_FTS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "what", "when", "where",
        "which", "who", "how", "why", "are", "was", "were", "have", "has",
        "had", "about", "from", "into", "your", "mine", "my", "our", "you",
        "did", "does", "today", "yesterday", "last", "please", "tell", "show",
    }
)


def detect_persona(query: str, explicit_persona: str = "auto") -> str:
    if explicit_persona and explicit_persona != "auto":
        return explicit_persona
    q = (query or "").lower()
    if any(w in q for w in ("stock", "watchlist", "portfolio", "market", "yield", "fed", "cpi", "ticker", "nvda", "spy", "oil", "bond")):
        return "investor"
    if any(w in q for w in ("repo", "git", "commit", "branch", "pytest", "unittest", "bug", "ml", "training", "harness", "mcp", "omlx", "splash", "python", "pytorch", "cuda", "mlx", "qwen", "thinking_budget", "diff")):
        return "coder"
    if any(w in q for w in ("paper", "loss", "gradient", "two-tower", "infonce", "quantization", "arxiv", "theorem", "derive", "algorithm", "experiment")):
        return "researcher"
    if any(w in q for w in ("homework", "worksheet", "algebra", "geometry", "explain simply", "quiz")):
        return "family_tutor"
    return "default"


def _build_fts_or_query(text: str, max_terms: int = 12) -> str:
    tokens = re.findall(r"[A-Za-z0-9_.\-/]{2,}", text or "")
    cleaned: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if low in _FTS_STOPWORDS or low in seen:
            continue
        seen.add(low)
        # Escape double quotes and quote every token so FTS5 never chokes on '-' or '/'
        safe = tok.replace('"', '""')
        cleaned.append(f'"{safe}"')
        if len(cleaned) >= max_terms:
            break
    return " OR ".join(cleaned)


def _extract_seed_entities(text: str) -> list[str]:
    """Extract likely entity phrases (tickers, CamelCase, snake_case, hyphenated repos, Proper Nouns)."""
    seeds: list[str] = []
    seen: set[str] = set()
    patterns = [
        r"\b[A-Z]{2,6}\b",                    # Tickers / acronyms: FOO, FRED, MLX
        r"\b[A-Za-z0-9]+[-_/][A-Za-z0-9._\-]+\b",  # repo-name, SymbolName paths
        r"\b[A-Z][a-zA-Z0-9]{2,}\b",         # Qwen4, Splash, TwoTowerModel
    ]
    for pat in patterns:
        for m in re.findall(pat, text or ""):
            low = m.lower()
            if low not in seen and low not in _FTS_STOPWORDS:
                seen.add(low)
                seeds.append(low)
    return seeds[:10]


class HybridRetriever:
    """Executes RRF hybrid search across Facts, Episodes, Entity Graph, and Mental Models."""

    def __init__(self, store: BrainStore, embedder: LocalEmbedder | None = None) -> None:
        self.store = store
        self.embedder = embedder

    def recall(
        self,
        query: str,
        *,
        user_id: str = "default",
        persona: str = "auto",
        limit: int = 8,
        include_historical: bool = False,
        bump_utility: bool = True,
    ) -> dict[str, Any]:
        canon_user = self.store.resolve_user(user_id)
        eff_persona = detect_persona(query, persona)
        fts_query = _build_fts_or_query(query)
        q_vec = self.embedder.embed_one(query) if (self.embedder is not None and query.strip()) else None

        fact_scores: dict[str, float] = defaultdict(float)
        fact_records: dict[str, dict[str, Any]] = {}
        ep_scores: dict[int, float] = defaultdict(float)
        ep_records: dict[int, dict[str, Any]] = {}
        graph_paths: list[dict[str, Any]] = []

        rrf_k = 40.0
        now_ts = time.time()

        with self.store._connect() as conn:
            # ── 1. FTS5 BM25 over Facts ────────────────────────────────────────
            if fts_query:
                rows = conn.execute(
                    f"""
                    SELECT f.id, f.subject, f.relation, f.object, f.category, f.persona,
                           f.confidence, f.valid_from, f.valid_to, f.utility_count, f.created_ts,
                           bm25(facts_fts) AS rank_score
                    FROM facts_fts
                    JOIN facts f ON f.id = facts_fts.fact_id
                    WHERE facts_fts MATCH ? AND f.user_id = ?
                    {"AND f.valid_to IS NULL" if not include_historical else ""}
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (fts_query, canon_user, max(16, limit * 3)),
                ).fetchall()
                for idx, r in enumerate(rows):
                    rec = dict(r)
                    fid = rec["id"]
                    fact_records[fid] = rec
                    fact_scores[fid] += 1.2 / (rrf_k + idx + 1)

            # ── 2. Vector Cosine over Facts (sqlite-vec) ──────────────────────
            if q_vec is not None:
                vrows = conn.execute(
                    f"""
                    SELECT v.distance, f.id, f.subject, f.relation, f.object, f.category, f.persona,
                           f.confidence, f.valid_from, f.valid_to, f.utility_count, f.created_ts
                    FROM (
                        SELECT fact_rowid, distance
                        FROM facts_vec
                        WHERE embedding MATCH ? AND k = ?
                    ) v
                    JOIN fact_rowid_map m ON m.fact_rowid = v.fact_rowid
                    JOIN facts f ON f.id = m.fact_id
                    WHERE f.user_id = ?
                    {"AND f.valid_to IS NULL" if not include_historical else ""}
                    ORDER BY v.distance ASC
                    LIMIT ?
                    """,
                    (q_vec, max(48, limit * 8), canon_user, max(16, limit * 3)),
                ).fetchall()
                for idx, r in enumerate(vrows):
                    rec = dict(r)
                    sim = max(0.0, 1.0 - float(rec.get("distance", 1.0)))
                    if sim <= 0.15:
                        continue
                    fid = rec["id"]
                    fact_records[fid] = rec
                    fact_scores[fid] += (1.0 + sim) / (rrf_k + idx + 1)

            # ── 3. HippoRAG-style 2-Hop Entity Graph Expansion ────────────────
            seeds = _extract_seed_entities(query)
            if seeds:
                # 1-hop edges touching any seed
                hop1_entities: dict[str, float] = {s: 1.0 for s in seeds}
                ph = ",".join("?" for _ in seeds)
                e1 = conn.execute(
                    f"""
                    SELECT src_norm, src_display, relation, dst_norm, dst_display, weight
                    FROM graph_edges
                    WHERE user_id = ? AND valid_to IS NULL
                      AND (src_norm IN ({ph}) OR dst_norm IN ({ph}))
                    ORDER BY weight DESC
                    LIMIT 25
                    """,
                    [canon_user, *seeds, *seeds],
                ).fetchall()
                for r in e1:
                    graph_paths.append(
                        {
                            "src": r["src_display"],
                            "relation": r["relation"],
                            "dst": r["dst_display"],
                            "hop": 1,
                        }
                    )
                    hop1_entities[r["src_norm"]] = max(hop1_entities.get(r["src_norm"], 0.0), float(r["weight"]) * 0.7)
                    hop1_entities[r["dst_norm"]] = max(hop1_entities.get(r["dst_norm"], 0.0), float(r["weight"]) * 0.7)

                # 2-hop associative expansion from discovered intermediate nodes
                new_nodes = [e for e in hop1_entities.keys() if e not in seeds][:12]
                if new_nodes:
                    ph2 = ",".join("?" for _ in new_nodes)
                    e2 = conn.execute(
                        f"""
                        SELECT src_norm, src_display, relation, dst_norm, dst_display, weight
                        FROM graph_edges
                        WHERE user_id = ? AND valid_to IS NULL
                          AND (src_norm IN ({ph2}) OR dst_norm IN ({ph2}))
                        ORDER BY weight DESC
                        LIMIT 25
                        """,
                        [canon_user, *new_nodes, *new_nodes],
                    ).fetchall()
                    for r in e2:
                        hop1_entities[r["src_norm"]] = max(hop1_entities.get(r["src_norm"], 0.0), float(r["weight"]) * 0.45)
                        hop1_entities[r["dst_norm"]] = max(hop1_entities.get(r["dst_norm"], 0.0), float(r["weight"]) * 0.45)
                        if len(graph_paths) < 20:
                            graph_paths.append(
                                {
                                    "src": r["src_display"],
                                    "relation": r["relation"],
                                    "dst": r["dst_display"],
                                    "hop": 2,
                                }
                            )

                # Pull active facts mentioning graph-reached entities
                reached = list(hop1_entities.keys())[:16]
                if reached:
                    ph3 = ",".join("?" for _ in reached)
                    grows = conn.execute(
                        f"""
                        SELECT id, subject, relation, object, category, persona, confidence,
                               valid_from, valid_to, utility_count, created_ts
                        FROM facts
                        WHERE user_id = ? AND valid_to IS NULL
                          AND (lower(subject) IN ({ph3}) OR lower(object) IN ({ph3}))
                        ORDER BY confidence DESC, utility_count DESC
                        LIMIT 24
                        """,
                        [canon_user, *reached, *reached],
                    ).fetchall()
                    for idx, r in enumerate(grows):
                        rec = dict(r)
                        fid = rec["id"]
                        fact_records[fid] = rec
                        w = max(
                            hop1_entities.get(rec["subject"].lower(), 0.2),
                            hop1_entities.get(rec["object"].lower(), 0.2),
                        )
                        fact_scores[fid] += (0.8 * w) / (rrf_k + idx + 1)

            # ── 4. FTS5 + Vector over Raw Episodes (Non-Lossy Exact Recall) ──
            if fts_query:
                erows = conn.execute(
                    """
                    SELECT e.id, e.uid, e.source, e.persona, e.content, e.created_at,
                           e.created_ts, e.utility_count, bm25(episodes_fts) AS rank_score
                    FROM episodes_fts
                    JOIN episodes e ON e.id = episodes_fts.rowid
                    WHERE episodes_fts MATCH ? AND e.user_id = ?
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (fts_query, canon_user, max(12, limit * 2)),
                ).fetchall()
                for idx, r in enumerate(erows):
                    rec = dict(r)
                    eid = int(rec["id"])
                    ep_records[eid] = rec
                    ep_scores[eid] += 1.2 / (rrf_k + idx + 1)

            if q_vec is not None:
                evrows = conn.execute(
                    """
                    SELECT v.distance, e.id, e.uid, e.source, e.persona, e.content,
                           e.created_at, e.created_ts, e.utility_count
                    FROM (
                        SELECT episode_id, distance
                        FROM episodes_vec
                        WHERE embedding MATCH ? AND k = ?
                    ) v
                    JOIN episodes e ON e.id = v.episode_id
                    WHERE e.user_id = ?
                    ORDER BY v.distance ASC
                    LIMIT ?
                    """,
                    (q_vec, max(40, limit * 8), canon_user, max(12, limit * 2)),
                ).fetchall()
                for idx, r in enumerate(evrows):
                    rec = dict(r)
                    sim = max(0.0, 1.0 - float(rec.get("distance", 1.0)))
                    if sim <= 0.15:
                        continue
                    eid = int(rec["id"])
                    ep_records[eid] = rec
                    ep_scores[eid] += (1.0 + sim) / (rrf_k + idx + 1)

        # Apply RUMS utility + recency + persona alignment multipliers
        for fid, rec in fact_records.items():
            mult = 1.0 + min(0.25, 0.03 * float(rec.get("utility_count", 0)))
            if rec.get("persona") == eff_persona:
                mult *= 1.15
            if rec.get("valid_to") is None:
                mult *= 1.15
            age_days = max(0.0, (now_ts - float(rec.get("created_ts", now_ts))) / 86400.0)
            mult *= 1.0 + 0.1 / (1.0 + age_days / 30.0)
            fact_scores[fid] *= float(rec.get("confidence", 0.9)) * mult

        ranked_facts = sorted(fact_scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        top_facts = [{**fact_records[fid], "rrf_score": round(score, 5)} for fid, score in ranked_facts]

        ranked_eps = sorted(ep_scores.items(), key=lambda kv: kv[1], reverse=True)[: max(4, limit // 2)]
        top_episodes = [{**ep_records[eid], "rrf_score": round(score, 5)} for eid, score in ranked_eps]

        if bump_utility and (top_facts or top_episodes):
            self.store.bump_utility(
                fact_ids=[f["id"] for f in top_facts],
                episode_ids=[e["id"] for e in top_episodes],
            )

        mental_models = self.store.get_mental_models(canon_user, persona=eff_persona)

        # Deduplicate graph paths cleanly
        seen_gp: set[tuple[str, str, str]] = set()
        uniq_paths: list[dict[str, Any]] = []
        for gp in graph_paths:
            key = (gp["src"].lower(), gp["relation"], gp["dst"].lower())
            if key not in seen_gp:
                seen_gp.add(key)
                uniq_paths.append(gp)

        return {
            "user_id": canon_user,
            "persona": eff_persona,
            "mental_models": mental_models,
            "facts": top_facts,
            "graph_paths": uniq_paths[:12],
            "episodes": top_episodes,
        }
