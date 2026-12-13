"""Memory Consolidation, Hindsight Reflect & Honcho Sleep-Time Dreamer.

Uses local Qwen4-35B-A3B on oMLX (`$OMLX_BASE_URL`) to:
  1. `retain(...)`: store immutable episode (with FTS5 + embedding) + extract typed
     bi-temporal facts & graph edges, automatically superseding contradicted claims.
  2. `dream_consolidate(...)` ("Sleep-Time Compute"): process unconsolidated episodes
     in idle batches, synthesize deductive/inductive Mental Models per Persona Peer Card,
     and resolve conflicts across surfaces (Open WebUI, Antigravity, Claude Code).
  3. `reflect(...)`: synthesize answers from recalled Mental Models + Bi-Temporal Facts
     + Graph Paths + Raw FTS5 Episodes.
  4. `sync_flywheel(...)`: ingest verified engineering wins/lessons from
     `$HARNESS_FLYWHEEL_DIR` into `user_id=DEFAULT_USER`, `persona="coder"`.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import urllib.request
from typing import Any

from personal_brain.embeddings import LocalEmbedder, default_omlx_url, read_api_key
from personal_brain.retriever import HybridRetriever
from personal_brain.store import PERSONAS, BrainStore, utc_now_iso

log = logging.getLogger("personal_brain.consolidator")

DEFAULT_USER = os.environ.get("PERSONAL_BRAIN_DEFAULT_USER", "default")
DEFAULT_CHAT_MODEL = os.environ.get("PERSONAL_BRAIN_MODEL", "qwen4-35b-a3b-oq4e")
FLYWHEEL_DIR = pathlib.Path(os.environ.get("HARNESS_FLYWHEEL_DIR", str(pathlib.Path(__file__).resolve().parent.parent / "flywheel")))


def _llm_json_chat(
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_CHAT_MODEL,
    base_url: str | None = None,
    max_tokens: int = 1200,
    thinking_budget: int = 768,
    temperature: float = 0.0,
    timeout_s: float = 60.0,
) -> str:
    eff_url = (base_url or default_omlx_url()).rstrip("/")
    if not eff_url:
        raise RuntimeError("OMLX_BASE_URL (or M5_OMLX_PORT) is not configured.")
    key = read_api_key()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "thinking_budget": thinking_budget,
    }
    req = urllib.request.Request(
        f"{eff_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        body = json.loads(r.read())
    return str(body["choices"][0]["message"].get("content") or "").strip()


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class MemoryConsolidator:
    """Retain, Reflect, and Sleep-Time Dream consolidation engine."""

    def __init__(
        self,
        store: BrainStore,
        embedder: LocalEmbedder | None = None,
        retriever: HybridRetriever | None = None,
        *,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.retriever = retriever or HybridRetriever(store, embedder=embedder)
        self.model = model
        self.base_url = (base_url if base_url is not None else default_omlx_url()).rstrip("/")

    def retain(
        self,
        content: str,
        *,
        user_id: str = "default",
        source: str = "manual",
        persona: str = "default",
        category: str = "auto",
        metadata: dict[str, Any] | None = None,
        extract_now: bool = True,
    ) -> dict[str, Any]:
        """Store an immutable episode immediately and optionally extract bi-temporal facts now."""
        canon_user = self.store.resolve_user(user_id)
        emb = self.embedder.embed_one(content) if self.embedder is not None else None
        ep_id, ep_uid = self.store.add_episode(
            user_id=canon_user,
            content=content,
            source=source,
            persona=persona if persona in PERSONAS else "default",
            metadata=metadata,
            embedding=emb,
            consolidated=0,
        )

        extracted_facts: list[str] = []
        if extract_now and len(content.strip()) >= 12:
            ok, extracted_facts = self._extract_and_apply(
                canon_user=canon_user,
                content=content,
                source=source,
                persona=persona,
                category=category,
                ep_uid=ep_uid,
                valid_from=utc_now_iso(),
            )
            if ok:
                self.store.mark_episodes_consolidated([ep_id])

        return {
            "user_id": canon_user,
            "episode_id": ep_id,
            "episode_uid": ep_uid,
            "extracted_facts_count": len(extracted_facts),
            "fact_ids": extracted_facts,
        }

    def _extract_and_apply(
        self,
        *,
        canon_user: str,
        content: str,
        source: str,
        persona: str,
        category: str,
        ep_uid: str,
        valid_from: str,
    ) -> tuple[bool, list[str]]:
        """Extract bi-temporal facts & graph edges from one episode and persist them."""
        existing_facts = self.store.get_active_facts(canon_user, limit=30)
        existing_str = "\n".join(
            f"- ({f['subject']} | {f['relation']} | {f['object']}) [cat={f['category']}]"
            for f in existing_facts
        )
        prompt = (
            f"Existing active facts for user:\n{existing_str or '(none)'}\n\n"
            f"New interaction/note from source={source} (explicit category hint={category}):\n"
            f"{content[:5000]}"
        )
        sys_msg = (
            "You are a precision Cognitive Memory Extractor. Extract ONLY clear, durable, non-trivial facts, "
            "entity relationships, portfolio/watchlist updates, expertise signals, or preferences. "
            "Do NOT invent facts or extract fleeting small talk.\n"
            "Return ONLY valid JSON with this schema:\n"
            "{\n"
            '  "facts": [\n'
            '    {"subject": "User or Entity", "relation": "snake_case_verb", "object": "concise value", '
            '"category": "expertise|finance|preference|project|hardware|personal", '
            '"persona": "default|researcher|coder|investor|family_tutor", '
            '"confidence": 0.9, '
            '"supersede_same_relation": false, '
            '"replaces_objects": []}\n'
            "  ],\n"
            '  "edges": [\n'
            '    {"src": "EntityA", "relation": "relates_to", "dst": "EntityB"}\n'
            "  ]\n"
            "}\n"
            "Rules:\n"
            "- Set `supersede_same_relation: true` ONLY for single-valued attributes (like primary_model, role, home_city, preferred_style).\n"
            "- For sold/dropped items (e.g. 'dropped FOO, added BAR'), emit the new active fact AND list old value(s) in `replaces_objects` (or add a historical event) so the old active state closes.\n"
            '- If nothing durable is present, return {"facts": [], "edges": []}.'
        )
        try:
            raw = _llm_json_chat(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                model=self.model,
                base_url=self.base_url,
                max_tokens=3072,
                thinking_budget=256,
            )
            parsed = _parse_json_object(raw)
            if parsed is None:
                log.warning("Extraction returned non-JSON/truncated output (len=%d): %r", len(raw), raw[:200])
                return False, []

            valid_facts = [
                f
                for f in (parsed.get("facts") or [])
                if isinstance(f, dict) and all(f.get(k) for k in ("subject", "relation", "object"))
            ]
            fact_texts = [
                f"[{f.get('category', 'general')}/{f.get('persona', 'default')}] {f['subject']} {f['relation']} {f['object']}"
                for f in valid_facts
            ]
            fact_embs = (
                self.embedder.embed_batch(fact_texts)
                if (self.embedder is not None and fact_texts)
                else None
            )
            extracted_facts: list[str] = []
            default_cat = category if category != "auto" else "general"
            default_persona = persona if persona in PERSONAS else "default"
            for idx, f in enumerate(valid_facts):
                fid = self.store.upsert_fact(
                    user_id=canon_user,
                    subject=str(f["subject"]),
                    relation=str(f["relation"]),
                    obj=str(f["object"]),
                    category=str(f.get("category") or default_cat),
                    persona=str(f.get("persona") or default_persona),
                    confidence=float(f.get("confidence", 0.9)),
                    valid_from=valid_from,
                    source_episode_uid=ep_uid,
                    embedding=fact_embs[idx] if fact_embs and idx < len(fact_embs) else None,
                    supersede_same_relation=bool(f.get("supersede_same_relation", False)),
                    exclusive_objects=[str(x) for x in (f.get("replaces_objects") or []) if x],
                )
                extracted_facts.append(fid)

            for ed in parsed.get("edges") or []:
                if isinstance(ed, dict) and ed.get("src") and ed.get("relation") and ed.get("dst"):
                    self.store.add_graph_edge(
                        user_id=canon_user,
                        src=str(ed["src"]),
                        relation=str(ed["relation"]),
                        dst=str(ed["dst"]),
                    )
            return True, extracted_facts
        except Exception as exc:
            log.warning("Fact extraction failed for episode %s: %s", ep_uid, exc)
            return False, []

    def dream_consolidate(self, *, user_id: str | None = None, batch_limit: int = 25) -> dict[str, Any]:
        """Honcho/Letta-inspired Sleep-Time Dreamer: consolidates episodes & synthesizes Persona Cards."""
        users = [self.store.resolve_user(user_id)] if user_id else self.store.list_users()
        summary_out: dict[str, Any] = {}

        for u in users:
            uncons = self.store.list_unconsolidated_episodes(u, limit=batch_limit)
            active_facts = self.store.get_active_facts(u, limit=60)
            models = self.store.get_mental_models(u)

            # First extract facts for any episodes skipped during fast async chat capture
            newly_extracted = 0
            succeeded_ids: list[int] = []
            for ep in uncons:
                content = str(ep.get("content") or "")
                if len(content.strip()) < 16:
                    succeeded_ids.append(int(ep["id"]))
                    continue
                ok, fact_ids = self._extract_and_apply(
                    canon_user=u,
                    content=content,
                    source=str(ep.get("source") or "dream"),
                    persona=str(ep.get("persona") or "default"),
                    category="auto",
                    ep_uid=str(ep.get("uid") or ""),
                    valid_from=str(ep.get("created_at") or utc_now_iso()),
                )
                newly_extracted += len(fact_ids)
                if ok:
                    succeeded_ids.append(int(ep["id"]))
            if succeeded_ids:
                self.store.mark_episodes_consolidated(succeeded_ids)

            # Refresh Mental Models (Honcho Peer Cards) when new evidence arrived or models empty
            if not uncons and models:
                summary_out[u] = {"episodes_processed": 0, "facts_added": 0, "personas_updated": []}
                continue

            active_facts = self.store.get_active_facts(u, limit=75)
            if not active_facts and not uncons:
                summary_out[u] = {"episodes_processed": 0, "facts_added": 0, "personas_updated": []}
                continue

            facts_block = "\n".join(
                f"- [{f['category']}/{f['persona']}] {f['subject']} {f['relation']} {f['object']} (conf={f['confidence']:.2f})"
                for f in active_facts
            )
            eps_block = "\n".join(
                f"- ({ep['created_at']}, {ep['source']}): {ep['content'][:450]}"
                for ep in uncons
            )
            prev_models = "\n".join(
                f"- {p}: {m['summary']}" for p, m in models.items()
            )
            dream_prompt = (
                "You are an offline Sleep-Time Dreaming Agent synthesizing deep, evolving Mental Models (Honcho Peer Cards) for one user.\n"
                "Infer BOTH explicit facts (watchlists, hardware specs, active projects) AND implicit user attributes "
                "(expertise level, preferred technical rigor, communication tone, what explanations to skip).\n"
                "Output ONLY valid JSON:\n"
                "{\n"
                '  "personas": {\n'
                '    "default": "<concise 2-4 sentence global synthesis of who the user is and how to talk to them>",\n'
                '    "researcher": "<optional ML/scientific expertise & depth calibration, or empty string>",\n'
                '    "coder": "<optional coding stack, repos, env conventions & workflow style, or empty string>",\n'
                '    "investor": "<optional watchlist/tickers, macro interests & financial style, or empty string>",\n'
                '    "family_tutor": "<optional tutoring level/preferences if applicable, or empty string>"\n'
                "  }\n"
                "}"
            )
            user_ctx = (
                f"Previous mental models:\n{prev_models or '(none)'}\n\n"
                f"Active verified facts:\n{facts_block or '(none)'}\n\n"
                f"Recent unconsolidated episodes:\n{eps_block or '(none)'}"
            )
            personas_updated: list[str] = []
            try:
                raw = _llm_json_chat(
                    [{"role": "system", "content": dream_prompt}, {"role": "user", "content": user_ctx}],
                    model=self.model,
                    base_url=self.base_url,
                    max_tokens=3072,
                    thinking_budget=384,
                )
                parsed = _parse_json_object(raw) or {}
                for p_name, p_summary in (parsed.get("personas") or {}).items():
                    if p_name in PERSONAS and isinstance(p_summary, str) and p_summary.strip():
                        self.store.upsert_mental_model(
                            user_id=u,
                            persona=p_name,
                            summary=p_summary.strip(),
                            evidence_delta=max(1, len(uncons)),
                        )
                        personas_updated.append(p_name)
            except Exception as exc:
                log.warning("Dream mental-model synthesis failed for %s: %s", u, exc)

            summary_out[u] = {
                "episodes_processed": len(uncons),
                "facts_added": newly_extracted,
                "personas_updated": personas_updated,
            }
        return {"timestamp_utc": utc_now_iso(), "users": summary_out}

    def reflect(self, question: str, *, user_id: str = "default", persona: str = "auto") -> dict[str, Any]:
        """Hindsight `Reflect`: answer complex questions by reasoning across recalled Mental Models, Facts, Graph & Episodes."""
        recalled = self.retriever.recall(question, user_id=user_id, persona=persona, limit=10, include_historical=True)
        mm_str = "\n".join(f"[{p}]: {m['summary']}" for p, m in recalled["mental_models"].items())
        facts_str = "\n".join(
            f"- ({'ACTIVE' if not f.get('valid_to') else 'SUPERSEDED ' + str(f['valid_to'])}) "
            f"{f['subject']} {f['relation']} {f['object']} [valid_from={f['valid_from']}]"
            for f in recalled["facts"]
        )
        graph_str = "\n".join(
            f"- {g['src']} --[{g['relation']}]--> {g['dst']} (hop={g['hop']})"
            for g in recalled["graph_paths"]
        )
        eps_str = "\n".join(
            f"- [{e['created_at']} | {e['source']}]: {e['content'][:500]}"
            for e in recalled["episodes"]
        )
        ctx = (
            f"Mental Models:\n{mm_str or '(none)'}\n\n"
            f"Facts (active + historical):\n{facts_str or '(none)'}\n\n"
            f"Graph Links:\n{graph_str or '(none)'}\n\n"
            f"Raw Episodes:\n{eps_str or '(none)'}"
        )
        ans = _llm_json_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are reflecting over a user's Personal-Brain memory store. Synthesize an accurate, "
                        "concise answer grounded strictly in the provided mental models, active/historical facts, "
                        "graph connections, and episodes. Distinguish current active state from superseded past state."
                    ),
                },
                {"role": "user", "content": f"Question: {question}\n\nMemory Context:\n{ctx}"},
            ],
            model=self.model,
            base_url=self.base_url,
            max_tokens=2048,
            thinking_budget=512,
        )
        return {
            "answer": ans,
            "persona": recalled["persona"],
            "facts_used": len(recalled["facts"]),
            "episodes_used": len(recalled["episodes"]),
        }

    def sync_flywheel(self, *, user_id: str = "default", limit: int = 10) -> dict[str, Any]:
        """Ingest recent harness-lab MCP run outcomes into the coder episodic/fact memory."""
        canon_user = self.store.resolve_user(user_id)
        mcp_runs = FLYWHEEL_DIR / "mcp_runs"
        if not mcp_runs.is_dir():
            return {"imported": 0}
        imported = 0
        # Track already imported run_ids via existing episodes metadata search
        with self.store._connect() as conn:
            existing = {
                r[0]
                for r in conn.execute(
                    "SELECT metadata_json FROM episodes WHERE user_id=? AND source='flywheel_mcp'",
                    (canon_user,),
                ).fetchall()
            }
        for sfile in sorted(mcp_runs.glob("*/summary.json"), reverse=True)[:limit]:
            try:
                s = json.loads(sfile.read_text())
                rid = s.get("run_id", sfile.parent.name)
                if any(rid in ex for ex in existing):
                    continue
                req_file = sfile.parent / "request.json"
                req_data = json.loads(req_file.read_text()) if req_file.is_file() else {}
                snippet = (
                    f"Harness MCP run {rid}: passed={s.get('passed')} model={s.get('model')} "
                    f"harness={s.get('harness_version')} wall={s.get('winner_wall_s')}s "
                    f"repo={req_data.get('repo_path', '')} task={str(req_data.get('task_prompt', ''))[:400]}"
                )
                self.retain(
                    snippet,
                    user_id=canon_user,
                    source="flywheel_mcp",
                    persona="coder",
                    category="project",
                    metadata={"run_id": rid},
                    extract_now=False,
                )
                imported += 1
            except Exception:
                continue
        return {"imported": imported}
