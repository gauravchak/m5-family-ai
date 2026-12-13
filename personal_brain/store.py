"""SQLite WAL + FTS5 + sqlite-vec + Bi-Temporal Facts + Entity Graph storage engine.

Design synthesized from:
  - Hindsight: 4 typed stores (Episodic Experiences, Bi-Temporal Facts, Entity Graph, Mental Models)
  - Zep / Graphiti: validity windows (`valid_from`, `valid_to`, `superseded_by`) for contradiction handling
  - Honcho: multi-persona Peer Cards (`default`, `researcher`, `coder`, `investor`, `family_tutor`)
  - 2026 Hybrid Log + Profile critique: immutable FTS5 episodic store preserves exact symbols/numbers/IDs
  - Strict multi-tenant isolation: every query scopes strictly by resolved `user_id`
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import sqlite_vec

from personal_brain.embeddings import EMBED_DIM

DEFAULT_DB_PATH = pathlib.Path(
    os.environ.get("PERSONAL_BRAIN_DB", str(pathlib.Path.home() / ".personal-brain" / "brain.db"))
)
DEFAULT_ALIASES_PATH = pathlib.Path.home() / ".personal-brain" / "user_aliases.json"

PERSONAS = ("default", "researcher", "coder", "investor", "family_tutor")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_entity(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip()).lower()


_VALID_USER_RE = re.compile(r"^[A-Za-z0-9._:@+-]{1,128}$")


def validate_aliases(raw: dict[str, Any] | None, *, max_hops: int = 2) -> dict[str, str]:
    """Validate user alias mappings, rejecting empty targets, invalid chars, cycles, and deep chains."""
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("Aliases config must be a JSON object mapping alias_id -> canonical_user_id.")
    cleaned: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"Alias entries must be strings: {k!r} -> {v!r}")
        ak = k.strip()
        av = v.strip()
        if not ak or not av:
            raise ValueError("Alias keys and canonical targets must be non-empty.")
        if not _VALID_USER_RE.fullmatch(ak) or not _VALID_USER_RE.fullmatch(av):
            raise ValueError(f"Invalid characters in user alias mapping: {ak!r} -> {av!r}")
        if ak == av:
            raise ValueError(f"Self-referential alias not allowed: {ak!r}")
        cleaned[ak] = av

    for start in cleaned:
        cur = start
        seen: set[str] = set()
        hops = 0
        while cur in cleaned:
            if cur in seen:
                raise ValueError(f"Cyclic alias detected involving {start!r}")
            seen.add(cur)
            cur = cleaned[cur]
            hops += 1
            if hops > max_hops:
                raise ValueError(f"Alias chain exceeds max depth ({max_hops}) starting at {start!r}")
    return cleaned


class BrainStore:
    """Thread-safe local cognitive memory database powered by SQLite WAL + FTS5 + sqlite-vec."""

    def __init__(
        self,
        db_path: pathlib.Path | str = DEFAULT_DB_PATH,
        embed_dim: int = EMBED_DIM,
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except Exception:
            pass
        self.embed_dim = embed_dim
        self._lock = threading.RLock()
        self._aliases: dict[str, str] = validate_aliases(aliases or {})
        if not aliases and DEFAULT_ALIASES_PATH.is_file():
            try:
                loaded = json.loads(DEFAULT_ALIASES_PATH.read_text(encoding="utf-8"))
                self._aliases.update(validate_aliases(loaded))
            except Exception as exc:
                raise ValueError(f"Invalid user aliases file {DEFAULT_ALIASES_PATH}: {exc}") from exc
        self._init_schema()

    def resolve_user(self, user_id: str) -> str:
        uid = (user_id or "default").strip()
        seen: set[str] = set()
        while uid in self._aliases and uid not in seen:
            seen.add(uid)
            uid = self._aliases[uid]
        return uid

    def set_alias(self, alias_id: str, canonical_user_id: str) -> None:
        with self._lock:
            candidate = dict(self._aliases)
            candidate[alias_id.strip()] = canonical_user_id.strip()
            self._aliases = validate_aliases(candidate)
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO user_aliases(alias_id, user_id, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(alias_id) DO UPDATE SET user_id=excluded.user_id, updated_at=excluded.updated_at",
                    (alias_id.strip(), canonical_user_id.strip(), utc_now_iso()),
                )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS user_aliases (
                    alias_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    uid TEXT NOT NULL UNIQUE,
                    user_id TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'chat',
                    persona TEXT NOT NULL DEFAULT 'default',
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{{}}',
                    created_at TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    utility_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_episodes_user_ts ON episodes(user_id, created_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_uncons ON episodes(user_id, consolidated, created_ts);

                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    content,
                    user_id UNINDEXED,
                    source UNINDEXED,
                    content='episodes',
                    content_rowid='id',
                    tokenize="unicode61 tokenchars '_-./'"
                );

                CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                    INSERT INTO episodes_fts(rowid, content, user_id, source)
                    VALUES (new.id, new.content, new.user_id, new.source);
                END;
                CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                    INSERT INTO episodes_fts(episodes_fts, rowid, content, user_id, source)
                    VALUES ('delete', old.id, old.content, old.user_id, old.source);
                END;

                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_vec USING vec0(
                    episode_id INTEGER PRIMARY KEY,
                    embedding float[{self.embed_dim}] distance_metric=cosine
                );

                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    object TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    persona TEXT NOT NULL DEFAULT 'default',
                    confidence REAL NOT NULL DEFAULT 0.9,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT DEFAULT NULL,
                    superseded_by TEXT DEFAULT NULL,
                    source_episode_uid TEXT DEFAULT NULL,
                    utility_count INTEGER NOT NULL DEFAULT 0,
                    created_ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_facts_active ON facts(user_id, valid_to, category);
                CREATE INDEX IF NOT EXISTS idx_facts_triple ON facts(user_id, subject, relation);

                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                    fact_text,
                    user_id UNINDEXED,
                    fact_id UNINDEXED,
                    tokenize="unicode61 tokenchars '_-./'"
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(
                    fact_rowid INTEGER PRIMARY KEY,
                    embedding float[{self.embed_dim}] distance_metric=cosine
                );

                CREATE TABLE IF NOT EXISTS fact_rowid_map (
                    fact_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_id TEXT NOT NULL UNIQUE REFERENCES facts(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS graph_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    src_norm TEXT NOT NULL,
                    src_display TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    dst_norm TEXT NOT NULL,
                    dst_display TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    valid_to TEXT DEFAULT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, src_norm, relation, dst_norm, valid_to)
                );
                CREATE INDEX IF NOT EXISTS idx_edges_src ON graph_edges(user_id, src_norm, valid_to);
                CREATE INDEX IF NOT EXISTS idx_edges_dst ON graph_edges(user_id, dst_norm, valid_to);

                CREATE TABLE IF NOT EXISTS mental_models (
                    user_id TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    evidence_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, persona)
                );
                """
            )
            # Load persisted aliases into memory
            for row in conn.execute("SELECT alias_id, user_id FROM user_aliases").fetchall():
                self._aliases.setdefault(row["alias_id"], row["user_id"])

    # ── Episodes (Immutable Raw Log + FTS5 + Vector) ───────────────────────────

    def add_episode(
        self,
        *,
        user_id: str,
        content: str,
        source: str = "chat",
        persona: str = "default",
        metadata: dict[str, Any] | None = None,
        embedding: bytes | None = None,
        created_at: str | None = None,
        created_ts: float | None = None,
        consolidated: int = 0,
    ) -> tuple[int, str]:
        canon_user = self.resolve_user(user_id)
        uid = uuid.uuid4().hex
        now_iso = created_at or utc_now_iso()
        now_ts = float(created_ts if created_ts is not None else time.time())
        meta_str = json.dumps(metadata or {})

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodes(uid, user_id, source, persona, content, metadata_json, created_at, created_ts, consolidated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, canon_user, source, persona, content, meta_str, now_iso, now_ts, consolidated),
            )
            ep_id = int(cur.lastrowid)
            if embedding is not None:
                conn.execute(
                    "INSERT INTO episodes_vec(episode_id, embedding) VALUES (?, ?)",
                    (ep_id, embedding),
                )
        return ep_id, uid

    def list_unconsolidated_episodes(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        canon_user = self.resolve_user(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, uid, source, persona, content, metadata_json, created_at, created_ts
                FROM episodes
                WHERE user_id = ? AND consolidated = 0
                ORDER BY created_ts ASC
                LIMIT ?
                """,
                (canon_user, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_episodes_consolidated(self, episode_ids: list[int]) -> None:
        if not episode_ids:
            return
        with self._lock, self._connect() as conn:
            placeholders = ",".join("?" for _ in episode_ids)
            conn.execute(f"UPDATE episodes SET consolidated = 1 WHERE id IN ({placeholders})", episode_ids)

    # ── Bi-Temporal Facts & Knowledge Graph ────────────────────────────────────

    def upsert_fact(
        self,
        *,
        user_id: str,
        subject: str,
        relation: str,
        obj: str,
        category: str = "general",
        persona: str = "default",
        confidence: float = 0.9,
        valid_from: str | None = None,
        source_episode_uid: str | None = None,
        embedding: bytes | None = None,
        supersede_same_relation: bool = False,
        exclusive_objects: list[str] | None = None,
    ) -> str:
        canon_user = self.resolve_user(user_id)
        subj_clean = subject.strip()
        rel_clean = re.sub(r"\s+", "_", relation.strip().lower())
        obj_clean = obj.strip()
        ts = time.time()
        vf = valid_from or utc_now_iso()
        new_id = uuid.uuid4().hex[:16]

        with self._lock, self._connect() as conn:
            # 1. Exact duplicate already active? Reinforce confidence & return existing id
            dup = conn.execute(
                """
                SELECT id, confidence FROM facts
                WHERE user_id = ? AND lower(subject) = lower(?) AND relation = ? AND lower(object) = lower(?) AND valid_to IS NULL
                """,
                (canon_user, subj_clean, rel_clean, obj_clean),
            ).fetchone()
            if dup is not None:
                new_conf = min(1.0, max(float(dup["confidence"]), float(confidence)))
                conn.execute("UPDATE facts SET confidence = ? WHERE id = ?", (new_conf, dup["id"]))
                return str(dup["id"])

            # 2. Temporal superseding (e.g. role/location/single-valued preference or explicitly replaced object)
            if supersede_same_relation:
                conn.execute(
                    """
                    UPDATE facts SET valid_to = ?, superseded_by = ?
                    WHERE user_id = ? AND lower(subject) = lower(?) AND relation = ? AND valid_to IS NULL
                    """,
                    (vf, new_id, canon_user, subj_clean, rel_clean),
                )
            elif exclusive_objects:
                for ex_obj in exclusive_objects:
                    conn.execute(
                        """
                        UPDATE facts SET valid_to = ?, superseded_by = ?
                        WHERE user_id = ? AND lower(subject) = lower(?) AND lower(object) = lower(?) AND valid_to IS NULL
                        """,
                        (vf, new_id, canon_user, subj_clean, ex_obj.strip()),
                    )

            conn.execute(
                """
                INSERT INTO facts(id, user_id, subject, relation, object, category, persona, confidence, valid_from, valid_to, source_episode_uid, created_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (new_id, canon_user, subj_clean, rel_clean, obj_clean, category, persona, float(confidence), vf, source_episode_uid, ts),
            )
            fact_text = f"[{category}/{persona}] {subj_clean} {rel_clean} {obj_clean}"
            conn.execute(
                "INSERT INTO facts_fts(fact_text, user_id, fact_id) VALUES (?, ?, ?)",
                (fact_text, canon_user, new_id),
            )
            cur = conn.execute("INSERT INTO fact_rowid_map(fact_id) VALUES (?)", (new_id,))
            frow = int(cur.lastrowid)
            if embedding is not None:
                conn.execute("INSERT INTO facts_vec(fact_rowid, embedding) VALUES (?, ?)", (frow, embedding))

            # Also maintain entity graph edge
            self._upsert_edge_conn(conn, canon_user, subj_clean, rel_clean, obj_clean, weight=float(confidence), supersede=supersede_same_relation, now_iso=vf)
        return new_id

    def invalidate_fact(self, *, user_id: str, fact_id_or_query: str, reason: str = "") -> int:
        canon_user = self.resolve_user(user_id)
        now_iso = utc_now_iso()
        q = fact_id_or_query.strip()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE facts SET valid_to = ?, superseded_by = ? WHERE user_id = ? AND id = ? AND valid_to IS NULL",
                (now_iso, f"forgotten:{reason}" if reason else "forgotten", canon_user, q),
            )
            if cur.rowcount > 0:
                return cur.rowcount
            # Match active facts containing query substring (ticker, entity, phrase)
            cur2 = conn.execute(
                """
                UPDATE facts SET valid_to = ?, superseded_by = ?
                WHERE user_id = ? AND valid_to IS NULL
                  AND (lower(object) LIKE ? OR lower(subject) LIKE ? OR lower(relation) LIKE ?)
                """,
                (now_iso, f"forgotten:{reason}" if reason else "forgotten", canon_user, f"%{q.lower()}%", f"%{q.lower()}%", f"%{q.lower()}%"),
            )
            return cur2.rowcount

    def _upsert_edge_conn(
        self,
        conn: sqlite3.Connection,
        canon_user: str,
        src: str,
        relation: str,
        dst: str,
        *,
        weight: float = 1.0,
        supersede: bool = False,
        now_iso: str,
    ) -> None:
        sn, dn = _norm_entity(src), _norm_entity(dst)
        if not sn or not dn:
            return
        if supersede:
            conn.execute(
                "UPDATE graph_edges SET valid_to = ? WHERE user_id = ? AND src_norm = ? AND relation = ? AND valid_to IS NULL",
                (now_iso, canon_user, sn, relation),
            )
        conn.execute(
            """
            INSERT INTO graph_edges(user_id, src_norm, src_display, relation, dst_norm, dst_display, weight, valid_to, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
            ON CONFLICT(user_id, src_norm, relation, dst_norm, valid_to)
            DO UPDATE SET weight = max(graph_edges.weight, excluded.weight), updated_at = excluded.updated_at
            """,
            (canon_user, sn, src.strip(), relation, dn, dst.strip(), weight, now_iso),
        )

    def add_graph_edge(
        self, *, user_id: str, src: str, relation: str, dst: str, weight: float = 1.0
    ) -> None:
        canon_user = self.resolve_user(user_id)
        with self._lock, self._connect() as conn:
            self._upsert_edge_conn(
                conn,
                canon_user,
                src,
                re.sub(r"\s+", "_", relation.strip().lower()),
                dst,
                weight=weight,
                supersede=False,
                now_iso=utc_now_iso(),
            )

    def get_active_facts(
        self, user_id: str, *, category: str | None = None, persona: str | None = None, limit: int = 80
    ) -> list[dict[str, Any]]:
        canon_user = self.resolve_user(user_id)
        clauses = ["user_id = ?", "valid_to IS NULL"]
        params: list[Any] = [canon_user]
        if category:
            clauses.append("category = ?")
            params.append(category)
        if persona and persona != "all":
            clauses.append("(persona = ? OR persona = 'default')")
            params.append(persona)
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, subject, relation, object, category, persona, confidence, valid_from, utility_count
                FROM facts
                WHERE {' AND '.join(clauses)}
                ORDER BY utility_count DESC, confidence DESC, created_ts DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_fact_history(self, user_id: str, subject_or_obj: str, limit: int = 20) -> list[dict[str, Any]]:
        canon_user = self.resolve_user(user_id)
        pat = f"%{subject_or_obj.strip().lower()}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, subject, relation, object, category, confidence, valid_from, valid_to, superseded_by
                FROM facts
                WHERE user_id = ? AND (lower(subject) LIKE ? OR lower(object) LIKE ? OR lower(relation) LIKE ?)
                ORDER BY created_ts DESC
                LIMIT ?
                """,
                (canon_user, pat, pat, pat, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Mental Models (Hindsight / Honcho Peer Cards) ──────────────────────────

    def upsert_mental_model(
        self, *, user_id: str, persona: str, summary: str, evidence_delta: int = 1
    ) -> None:
        canon_user = self.resolve_user(user_id)
        p = persona if persona in PERSONAS else "default"
        now_iso = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mental_models(user_id, persona, summary, evidence_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, persona) DO UPDATE SET
                    summary = excluded.summary,
                    evidence_count = mental_models.evidence_count + ?,
                    updated_at = excluded.updated_at
                """,
                (canon_user, p, summary.strip(), max(1, evidence_delta), now_iso, max(0, evidence_delta)),
            )

    def get_mental_models(self, user_id: str, persona: str | None = None) -> dict[str, dict[str, Any]]:
        canon_user = self.resolve_user(user_id)
        with self._connect() as conn:
            if persona and persona != "all":
                rows = conn.execute(
                    "SELECT persona, summary, evidence_count, updated_at FROM mental_models WHERE user_id = ? AND (persona = ? OR persona = 'default')",
                    (canon_user, persona),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT persona, summary, evidence_count, updated_at FROM mental_models WHERE user_id = ?",
                    (canon_user,),
                ).fetchall()
            return {r["persona"]: dict(r) for r in rows}

    def bump_utility(self, *, fact_ids: list[str] = (), episode_ids: list[int] = ()) -> None:
        with self._lock, self._connect() as conn:
            if fact_ids:
                ph = ",".join("?" for _ in fact_ids)
                conn.execute(f"UPDATE facts SET utility_count = utility_count + 1 WHERE id IN ({ph})", list(fact_ids))
            if episode_ids:
                ph = ",".join("?" for _ in episode_ids)
                conn.execute(f"UPDATE episodes SET utility_count = utility_count + 1 WHERE id IN ({ph})", list(episode_ids))

    def list_users(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT user_id FROM episodes UNION SELECT DISTINCT user_id FROM facts UNION SELECT DISTINCT user_id FROM mental_models"
            ).fetchall()
            return [r[0] for r in rows]

    def stats(self, user_id: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            if user_id:
                cu = self.resolve_user(user_id)
                ep_total = conn.execute("SELECT COUNT(*) FROM episodes WHERE user_id=?", (cu,)).fetchone()[0]
                ep_uncons = conn.execute("SELECT COUNT(*) FROM episodes WHERE user_id=? AND consolidated=0", (cu,)).fetchone()[0]
                f_active = conn.execute("SELECT COUNT(*) FROM facts WHERE user_id=? AND valid_to IS NULL", (cu,)).fetchone()[0]
                f_hist = conn.execute("SELECT COUNT(*) FROM facts WHERE user_id=? AND valid_to IS NOT NULL", (cu,)).fetchone()[0]
                edges = conn.execute("SELECT COUNT(*) FROM graph_edges WHERE user_id=? AND valid_to IS NULL", (cu,)).fetchone()[0]
                models = conn.execute("SELECT persona FROM mental_models WHERE user_id=?", (cu,)).fetchall()
                return {
                    "user_id": cu,
                    "episodes_total": ep_total,
                    "episodes_unconsolidated": ep_uncons,
                    "facts_active": f_active,
                    "facts_superseded": f_hist,
                    "graph_edges": edges,
                    "personas": [m[0] for m in models],
                }
            return {
                "users": self.list_users(),
                "episodes_total": conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
                "facts_active": conn.execute("SELECT COUNT(*) FROM facts WHERE valid_to IS NULL").fetchone()[0],
                "graph_edges": conn.execute("SELECT COUNT(*) FROM graph_edges WHERE valid_to IS NULL").fetchone()[0],
            }
