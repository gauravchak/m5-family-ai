# Optimizing the Coding & ML Harness for Your Setup (`harness_lab`)

Model weights aren't the only lever — in our M5 Pro experiments, upgrading a lean coding harness (`v0 → v1`: adding deterministic `ripgrep`, AST `outline_file`, `py_compile` syntax guard, and loop protection) delivered a **`+26.7%` accuracy jump** on the *same* weights, while overstuffing prompts (`v2`) regressed accuracy by `-10%` to `-15%`.

This repo includes a self-contained evaluation harness (`harness_lab/` + `tasks/`) so you can **measure, ablate, and optimize** the harness for your own Mac and your own codebases.

---

## 1. Quick Sanity Check (Zero LLM Calls)

Confirm every benchmark workspace initializes cleanly and fails *before* an agent edits anything:

```bash
python -m harness_lab.runner --dry-check
```

---

## 2. Baseline vs. Improved Harness (`v0` vs. `v1`)

Compare raw tool loop (`harness_v0`) against the EDG + AutoHarness guard loop (`harness_v1`) on the self-contained public + research tasks:

```bash
# Baseline raw loop
python -m harness_lab.runner \
  --harness harness_lab.harness_v0 \
  --model qwen4-35b-a3b-oq4e \
  --concurrency 2 \
  --run-id baseline_v0

# Lean EDG + loop-guard harness
python -m harness_lab.runner \
  --harness harness_lab.harness_v1 \
  --model qwen4-35b-a3b-oq4e \
  --thinking-budget 1536 \
  --concurrency 2 \
  --run-id tuned_v1
```

Inspect `runs/<run_id>/scorecard.md` for `pass@1` across `dev` vs. `heldout`, ML validity, KV cache hit %, tokens/solved, and wall-clock time.

---

## 3. Adding Your Own Repo Tasks (`tasks/custom_tasks.py`)

Never mix personal repo tasks into git — copy the template to a gitignored file:

```bash
cp tasks/custom_tasks.example.py tasks/custom_tasks.py
```

Define 5–10 real bugs/features from your own projects inside `tasks/custom_tasks.py` (splitting `dev` for debugging traces and `heldout` for strict overfitting gates):

```bash
python -m harness_lab.runner --tier custom --dry-check
python -m harness_lab.runner --tier custom --harness harness_lab.harness_v1 --model qwen4-35b-a3b-oq4e --k 3 --sample-temp 0.35 --run-id custom_bo3
```

---

## 4. Iterative Harness RSI Loop (For Your Agent or Manually)

Follow the **Meta-Harness / Regularized RSI** protocol:
1. **Run Dev (`--split dev`):** Inspect failures inside `runs/<run_id>/dev/<task_id>/attempt_0/{verify.log,trace.jsonl,patch.diff}` (never peek at `heldout` traces while iterating!).
2. **Categorize failure causes:**
   - **Looping / malformed tool call** → tighten `tools_v1.py` / duplicate-call guard.
   - **Forgot final artifact / missed verification check** → add an `AutoHarness` completion guard in a new `harness_v1_next.py`.
   - **Thinking-token budget exhaustion** → sweep `--thinking-budget 384 768 1536` (our M5 Pro runs showed `384` often maximizes `pass@1` on `Qwen4-oQ4e`, while `1536` helps harder multi-file edits).
   - **Close-call variance** → enable `--k 3 --sample-temp 0.35` (`Best-of-3`, or `mode="auto"` inside `local_solve_subtask`).
3. **Gate promotion on Held-Out (`--split heldout`):** Keep the new harness only if it improves `dev` *without* regressing `heldout` or bloating prompt tokens.

### Using the Built-In Flywheel Telemetry (`mcp_server.py` + `flywheel_hook.py`)
Real subtasks delegated via `m5-local-harness` (`local_solve_subtask`) log execution traces into `$HARNESS_FLYWHEEL_DIR/mcp_runs/` (`HARNESS_REPO_ROOT` defaults to `~/code`, `HARNESS_FLYWHEEL_DIR` defaults to `./flywheel`), and `flywheel_hook.py` passively captures sanitized tool usage stats into `$HARNESS_FLYWHEEL_DIR/sessions.jsonl` so you can turn real production misses into new `tasks/custom_tasks.py` regression tests.

Example Antigravity hook configuration (`~/.gemini/antigravity/hooks.json`) pointing at your local checkout:
```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "run_command|edit_file|write_file",
        "hooks": [{ "type": "command", "command": "/path/to/py313base/bin/python -m harness_lab.flywheel_hook" }]
      }
    ],
    "Stop": [
      {
        "hooks": [{ "type": "command", "command": "/path/to/py313base/bin/python -m harness_lab.flywheel_hook" }]
      }
    ]
  }
}
```

---

## 5. Future Expansion Checkpoints: Cold Search (`Infino`) & Safe RL Trajectories

Review usage logs (`brain_status`, `flywheel/sessions.jsonl`, Open WebUI DB size) periodically before adding infrastructure:

| Trigger Metric | Threshold to Check | Action to Consider |
| :--- | :--- | :--- |
| **Repo / Trace Corpus Size** | >50k files across active repos or >50k archived turns where `rg`/FTS5 slows down | Benchmark embedded `infino` / `supergrep` locally using `qwen3-embedding-4b-4bit` (`oMLX`, pinned offline, local disk storage only) |
| **Personal-Brain Recall Latency** | p95 `brain_recall` > `250 ms` or DB > `100k` episodes | Archive consolidated old episodes cleanly into cold Parquet while keeping active facts & entity graph in SQLite WAL |
| **RL / SFT / DPO Post-Training Readiness** | >1,000 curated opt-in preferences + passing `harness_lab` trajectories | Turn captured `(prompt, chosen_response, rejected_retry)` pairs and verified coding diffs into local MLX LoRA / DPO fine-tunes |

### Safe Trajectory Capture Design for Future RL / Fine-Tuning
- **Separate Raw Trajectories from Memory:** Keep long-term semantic memory (`brain.db`) clean while storing opted-in raw turns under per-user `0600` JSONL logs (`~/.personal-brain/trajectories/<canonical_user_id>/YYYY-MM.jsonl`).
- **Capture Rich Signals:** Record the injected `<personal_intelligence>` prompt context, model ID, reasoning tokens (`reasoning_content`), tool inputs/outputs, plus outcome/preference markers (**Open WebUI message ratings**, **"Regenerate" retry pairs `(rejected, accepted)`**, and verifier **`pass`/`fail`** scores in `harness_lab`).
- **Consent & Redaction First:** Default `consent_for_training: false` per household account, honor `X-No-Log: 1` bypass headers, strip Bearer/API credentials before writing, and purge deleted threads/users cleanly before curating any training dataset.
