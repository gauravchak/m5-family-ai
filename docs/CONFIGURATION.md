# Configuration, Profiles & Memory Budget (`M5 Family AI`)

This document centralizes every environment variable, deployment profile, and Apple Silicon unified memory guideline.

---

## 1. Deployment Profiles

Pick the profile that matches your household:

| Profile | Active Services | Best For | Security Posture |
| :--- | :--- | :--- | :--- |
| **`Family Basic` (Recommended Start)** | `oMLX`, `Brain Gateway`, `Open WebUI`, `Personal-Brain` | Families wanting private chat, photo/PDF homework help, isolated personal memory, and optional `opencode-local` | **No remote shell-exec service.** Only scoped `pb-...` tokens and invite-only Open WebUI accounts leave the server. |
| **`Family + Developer`** | All of `Family Basic` + **`m5-local-harness`** (`claude-local`, `harness-lab`, `agy`, `copilot`) | Developers running local coding agents + harness benchmarking from trusted laptops | **Admin-only `Harness MCP`** (default `127.0.0.1`; only bind LAN or share `~/.omlx/api_key` with admin dev devices). |

To run `Family Basic` without `Harness MCP`, simply skip loading `com.local.harness-mcp.plist` (or bind it with `--host 127.0.0.1`).

---

## 2. Tested Model Lineup & 48 GB Unified Memory Budget

| Model Folder (`~/.omlx/models/`) | Quant / Draft | Wired Footprint (approx.) | Tested Context (`max_context`) | Role |
| :--- | :--- | :---: | :---: | :--- |
| `qwen4-35b-a3b-oq4e` (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) | `oQ4e` + `DFlash 2` + `qwen4_ple_ssd_offload: true`, `trust_remote_code: true` | ~25 GB | **`65,536`** *(model arch supports up to 1M)* | Primary coder, PDF RAG, text reasoning |
| `gemma-4-26b-a4b-it-4bit` (`mlx-community/gemma-4-26b-a4b-it-4bit`) | `4-bit` + `TurboQuant 4-bit` KV | ~15 GB | `65,536` | Vision / handwritten homework photos |
| `qwen3-embedding-4b-4bit` (`mlx-community/Qwen3-Embedding-4B-4bit-DWQ`) | `4-bit DWQ` | ~2.3 GB | `8,192` | Shared 2560-dim embeddings (`Open WebUI` + `Personal-Brain`) |

### Memory Contention & LRU Eviction Behavior
- With `qwen4-35b-a3b-oq4e` (~25 GB) + `qwen3-embedding-4b-4bit` (~2.3 GB) + macOS/Open WebUI (~6–8 GB), idle wired memory sits comfortably around **34–36 GB** out of **48 GB**.
- Calling **`gemma-4-26b-a4b-it-4bit`** (~15 GB) for a homework photo pushes combined weight demand past `oMLX`'s `model_memory_limit` (`42 GB` in `deploy/configs/omlx_settings.example.json`), triggering automatic LRU eviction of Qwen4 and a **~5–15s cold reload** when switching back. That is expected and safe, though family members should avoid alternating Vision and Text models rapidly under heavy coding benchmarks.
- All templates (`omlx_settings.example.json`, `opencode.example.json`, `copilot_providers.example.json`, `m5-local-setup.sh`) standardize on **`65,536`** context length as the verified practical default for a 48 GB machine.

---

## 3. Environment Variables Reference

| Variable | Default | Used By | Purpose |
| :--- | :--- | :--- | :--- |
| `M5_OMLX_PORT`, `M5_BRAIN_GW_PORT`, `M5_OPENWEBUI_PORT`, `M5_HARNESS_MCP_PORT`, `M5_PERSONAL_BRAIN_PORT` | **Required (no defaults)** — run `deploy/bin/choose_ports.sh` | `setup_server.sh`, `m5-local-setup.sh`, servers | Free random ports (`7000..17000`) assigned at setup |
| `OMLX_API_KEY` | reads `~/.omlx/api_key` | `oMLX`, `personal_brain`, `harness_lab`, `deploy/` | Admin/master Bearer token for `oMLX`, `Harness MCP`, and admin access to `Brain Gateway` / `Personal-Brain` |
| `OMLX_BASE_URL` | built from `M5_OMLX_PORT` if set | `personal_brain`, `harness_lab` | Upstream inference server URL (`http://127.0.0.1:$M5_OMLX_PORT/v1`) |
| `OMLX_CHAT_MODEL` | `qwen4-35b-a3b-oq4e` | `personal_brain` | Model used for Sleep-Time Dreamer fact extraction & reflection |
| `OMLX_EMBED_MODEL` | `qwen3-embedding-4b-4bit` | `personal_brain` | 2560-dim local embedding model |
| `PERSONAL_BRAIN_DB` | `~/.personal-brain/brain.db` | `personal_brain` | SQLite WAL + FTS5 + `sqlite-vec` database path |
| `PERSONAL_BRAIN_API_KEY` | falls back to `OMLX_API_KEY` / `~/.omlx/api_key` | `personal_brain.server`, `personal_brain.gateway` | Optional distinct admin token for Brain services |
| `PERSONAL_BRAIN_KEYS_FILE` | `~/.personal-brain/gateway_keys.json` | `personal_brain.server`, `personal_brain.gateway` | Per-user scoped `pb-...` token map (`deploy/configs/gateway_keys.example.json`) |
| `PERSONAL_BRAIN_ALIASES_FILE` | `~/.personal-brain/user_aliases.json` | `personal_brain.server`, `personal_brain.gateway` | Maps Open WebUI UUIDs to logical usernames (`deploy/configs/user_aliases.example.json`) |
| `PERSONAL_BRAIN_URL` | built from `M5_PERSONAL_BRAIN_PORT` if set | `harness_lab.mcp_server`, `gateway.py` | URL for `<personal_intelligence>` context & turn capture (`http://127.0.0.1:$M5_PERSONAL_BRAIN_PORT`) |
| `MCP_ALLOWED_HOSTS` | `127.0.0.1:*,localhost:*,*.local:*,*.ts.net:*` | `personal_brain.server`, `harness_lab.mcp_server` | DNS-rebinding protection allowlist for Streamable HTTP MCP |
| `HARNESS_REPO_ROOT` | `~/code` | `harness_lab.mcp_server` | Parent directory where target git repos reside |
| `HARNESS_FLYWHEEL_DIR` | `<repo>/flywheel` | `harness_lab.mcp_server` | Storage for `mcp_runs.jsonl` and passive trace events (`0700`) |
| `HARNESS_PYTHON` | `sys.executable` (`~/py313base/bin/python` recommended) | `harness_lab.mcp_server`, `setup_server.sh` | Python interpreter used by sandboxed verifiers and MCP servers |
| `HARNESS_ALLOW_UNSAFE_VERIFY` | `0` (disabled) | `harness_lab.mcp_server` | Set to `1` only in trusted local admin workflows if `verify_cmd` needs arbitrary shell syntax beyond `{pytest, python, python3, ruff, uv}` |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` (set by `claude-local`) | `claude-local` | Disables Anthropic telemetry/update traffic for offline LAN coding |
| `COPILOT_OFFLINE` | *(optional)* | GitHub Copilot CLI | Recommended (`export COPILOT_OFFLINE=true`) if offline / preventing cloud fallback |
| `SECRET_AUDIT_EXTRA_TERMS` | empty | `scripts/secret_audit.py` | Comma-separated personal terms (hostnames, LAN IPs, usernames) to verify zero leaks before `git push` |

---

## 4. Open WebUI Extension Valves (`deploy/openwebui/`)

When installing extensions inside Open WebUI (**Workspace -> Functions / Tools**), configure their **Valves** UI (especially if `open-webui` runs without reading `~/.omlx/api_key` on disk):

1. **`personal_intelligence_filter.py`**
   - `brain_url`: `http://127.0.0.1:<M5_PERSONAL_BRAIN_PORT>` (reads `PERSONAL_BRAIN_URL` / `M5_PERSONAL_BRAIN_PORT` or set in Valve)
   - `brain_api_key`: Master/admin key (or leave blank to read `PERSONAL_BRAIN_API_KEY` / `OMLX_API_KEY` / `~/.omlx/api_key`)
2. **`qwen4_deep_think_pipe.py`** *(Multi-Pass Answer Refinement)*
   - `BASE_URL`: `http://127.0.0.1:<M5_OMLX_PORT>/v1` (reads `OMLX_BASE_URL` / `M5_OMLX_PORT` or set in Valve)
   - `OMLX_API_KEY`: Optional Valve override (falls back to `OMLX_API_KEY` env or `~/.omlx/api_key`)
   - `CONFIDENCE_THRESHOLD`: `8`, `DIVERSE_SAMPLES`: `2` (bounded concurrency semaphore `2`)
3. **`market_data_tool.py`**
   - No key required; enforces 60s snapshot caching and bounded concurrency (`4`) across Yahoo Finance and FRED.

---

## 5. Persistent macOS LaunchAgents vs. Sleep Settings

- `sudo pmset -a sleep 0 standby 0 ...` keeps the Mac mini awake once logged in and powers it back on after an outage (`autorestart 1`).
- **Important macOS FileVault / Login-Session Caveat:** `~/Library/LaunchAgents/*.plist` runs inside `gui/$(id -u)` — it starts **when your macOS user account signs into the GUI session**, not before login after an unattended cold reboot or FileVault unlock.
- Modern `launchctl` lifecycle commands (matching `deploy/bin/setup_server.sh`):
  ```bash
  # Start / reload a single service
  launchctl bootout gui/$(id -u)/com.local.personal-brain 2>/dev/null || true
  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.personal-brain.plist
  launchctl kickstart -k gui/$(id -u)/com.local.personal-brain
  ```
