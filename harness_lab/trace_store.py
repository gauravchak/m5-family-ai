"""Meta-Harness filesystem trace store & scorecard generator.

Layout:
  runs/<run_id>/
    harness_snapshot/        # Frozen copy of harness source code for this run
    dev/<task_id>/attempt_<i>/{trace.jsonl, patch.diff, verify.log, result.json}
    heldout/<task_id>/attempt_<i>/{result.json}  # Traces stored separately in _heldout_private/
    summary.json
    scorecard.md
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
from datetime import datetime, timezone
from typing import Any


class TraceStore:
    def __init__(
        self,
        runs_root: pathlib.Path,
        run_id: str | None = None,
        *,
        overwrite: bool = False,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or f"run_{ts}"
        self.run_dir = (runs_root / self.run_id).resolve()
        if self.run_dir.exists() and any(self.run_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Run directory already exists: {self.run_dir}. Pass --overwrite or use a unique --run-id."
            )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "harness_snapshot").mkdir(exist_ok=True)
        (self.run_dir / "dev").mkdir(exist_ok=True)
        (self.run_dir / "heldout").mkdir(exist_ok=True)
        for p in (runs_root, self.run_dir, self.run_dir / "dev", self.run_dir / "heldout"):
            try:
                os.chmod(p, 0o700)
            except Exception:
                pass

    def snapshot_harness(self, source_paths: list[pathlib.Path]) -> None:
        snap = self.run_dir / "harness_snapshot"
        for src in source_paths:
            if src.is_file():
                shutil.copy2(src, snap / src.name)

    def save_attempt(
        self,
        *,
        split: str,
        task_id: str,
        attempt_idx: int,
        result_record: dict[str, Any],
        trace: list[dict[str, Any]],
        patch_diff: str,
        verify_log: str,
    ) -> pathlib.Path:
        # Strict anti-overfitting separation:
        # dev/ stores full raw traces for Meta-Harness proposer causal debugging;
        # heldout/ stores only aggregate pass/fail metrics while raw traces go to _heldout_private/.
        out_dir = self.run_dir / split / task_id / f"attempt_{attempt_idx}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(result_record, indent=2) + "\n")

        if split == "dev":
            trace_dir = out_dir
        else:
            trace_dir = self.run_dir / "_heldout_private" / task_id / f"attempt_{attempt_idx}"
            trace_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.run_dir / "_heldout_private", 0o700)
            except Exception:
                pass

        with (trace_dir / "trace.jsonl").open("w", encoding="utf-8") as f:
            for item in trace:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        (trace_dir / "patch.diff").write_text(patch_diff)
        (trace_dir / "verify.log").write_text(verify_log)
        return out_dir

    def write_summary(self, metadata: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
        by_split: dict[str, list[dict[str, Any]]] = {"dev": [], "heldout": []}
        by_tier: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            by_split.setdefault(r["split"], []).append(r)
            by_tier.setdefault(r["tier"], []).append(r)

        def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
            if not items:
                return {"tasks": 0}
            tasks_map: dict[str, list[dict[str, Any]]] = {}
            for it in items:
                tasks_map.setdefault(it["task_id"], []).append(it)
            n_tasks = len(tasks_map)
            pass_at_1 = sum(1 for attempts in tasks_map.values() if attempts[0]["passed"])
            pass_at_k = sum(1 for attempts in tasks_map.values() if any(a["passed"] for a in attempts))
            ml_tasks = {tid: att for tid, att in tasks_map.items() if att[0].get("ml_check")}
            ml_pass = sum(1 for att in ml_tasks.values() if att[0]["passed"])
            total_prompt = sum(it["prompt_tokens"] for it in items)
            total_comp = sum(it["completion_tokens"] for it in items)
            total_cached = sum(it["cached_tokens"] for it in items)
            total_wall = sum(it["wall_time_s"] for it in items)
            solved = [it for it in items if it["passed"]]
            avg_tokens_solved = (
                round(sum(it["prompt_tokens"] + it["completion_tokens"] for it in solved) / len(solved), 1)
                if solved
                else None
            )
            kv_hit_pct = round(100.0 * total_cached / total_prompt, 1) if total_prompt > 0 else 0.0
            return {
                "tasks": n_tasks,
                "attempts": len(items),
                "pass_at_1_count": pass_at_1,
                "pass_at_1_pct": round(100.0 * pass_at_1 / n_tasks, 1),
                "pass_at_k_count": pass_at_k,
                "pass_at_k_pct": round(100.0 * pass_at_k / n_tasks, 1),
                "ml_tasks": len(ml_tasks),
                "ml_validity_pct": round(100.0 * ml_pass / len(ml_tasks), 1) if ml_tasks else None,
                "kv_cache_hit_pct": kv_hit_pct,
                "total_tokens": total_prompt + total_comp,
                "avg_tokens_per_solved": avg_tokens_solved,
                "total_wall_s": round(total_wall, 1),
                "avg_wall_s": round(total_wall / len(items), 1),
            }

        summary = {
            "run_id": self.run_id,
            "metadata": metadata,
            "overall": aggregate(records),
            "by_split": {k: aggregate(v) for k, v in by_split.items() if v},
            "by_tier": {k: aggregate(v) for k, v in by_tier.items() if v},
            "tasks": records,
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (self.run_dir / "scorecard.md").write_text(self._render_markdown(summary))
        return summary

    def _render_markdown(self, s: dict[str, Any]) -> str:
        ov = s["overall"]
        meta = s["metadata"]
        lines = [
            f"# Harness Lab Scorecard — `{s['run_id']}`",
            "",
            f"- **Harness:** `{meta.get('harness_version')}`",
            f"- **Model:** `{meta.get('model')}` (`{meta.get('base_url')}`)",
            f"- **Timestamp (UTC):** `{meta.get('timestamp_utc')}`",
            "",
            "## Summary by Split",
            "",
            "| Split | Tasks | `pass@1` | `pass@k` | ML Validity | KV Cache Hit | Avg Tokens/Solved | Total Wall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, stats in [("overall", ov), *[(k, v) for k, v in s["by_split"].items()]]:
            ml_str = f"{stats['ml_validity_pct']}%" if stats.get("ml_validity_pct") is not None else "—"
            tok_str = f"{stats['avg_tokens_per_solved']:,.0f}" if stats.get("avg_tokens_per_solved") else "—"
            lines.append(
                f"| **{label}** | {stats['tasks']} | {stats['pass_at_1_count']}/{stats['tasks']} ({stats['pass_at_1_pct']}%) "
                f"| {stats['pass_at_k_count']}/{stats['tasks']} ({stats['pass_at_k_pct']}%) "
                f"| {ml_str} | {stats['kv_cache_hit_pct']}% | {tok_str} | {stats['total_wall_s']}s |"
            )

        lines += [
            "",
            "## Summary by Tier",
            "",
            "| Tier | Tasks | `pass@1` | `pass@k` | KV Cache Hit | Avg Wall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for tier, stats in s["by_tier"].items():
            lines.append(
                f"| `{tier}` | {stats['tasks']} | {stats['pass_at_1_count']}/{stats['tasks']} ({stats['pass_at_1_pct']}%) "
                f"| {stats['pass_at_k_count']}/{stats['tasks']} ({stats['pass_at_k_pct']}%) "
                f"| {stats['kv_cache_hit_pct']}% | {stats['avg_wall_s']}s |"
            )

        lines += [
            "",
            "## Per-Task Breakdown",
            "",
            "| Task ID | Tier | Split | Pass | Turns | Tools | Tokens (P/C) | KV Hit | Wall | Stop |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for r in s["tasks"]:
            kv = round(100.0 * r["cached_tokens"] / r["prompt_tokens"], 1) if r["prompt_tokens"] else 0.0
            badge = "PASS" if r["passed"] else "FAIL"
            lines.append(
                f"| `{r['task_id']}` | {r['tier']} | {r['split']} | **{badge}** | {r['turns']} | {r['tool_calls_count']} "
                f"| {r['prompt_tokens']:,}/{r['completion_tokens']:,} | {kv}% | {r['wall_time_s']}s | {r['stop_reason']} |"
            )
        return "\n".join(lines) + "\n"
