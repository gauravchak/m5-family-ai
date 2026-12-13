# Configuration, Profiles & Memory Budget (`M5 Family AI`)

This document centralizes deployment profiles, `~/.config/m5-local/config.json`, environment variables, Open WebUI settings, and Apple Silicon unified memory limits.

---

## 1. Deployment Profiles

Pick the profile that matches your household (`--profile` in `setup_server.sh`):

| Profile | Active Services | Default Binds | Best For |
| :--- | :--- | :--- | :--- |
| **`family-basic` (Default & Recommended)** | `oMLX`, `Personal-Brain`, `Brain Gateway`, `Open WebUI` | `oMLX` & `Brain` -> **`127.0.0.1`**; `Gateway` & `Open WebUI` -> `0.0.0.0` | Households wanting private chat, photo/PDF homework help, isolated per-user memory, and `opencode-local`. **Zero remote shell-exec (`Harness MCP` disabled).** |
| **`developer`** | All of `family-basic` + **`m5-local-harness`** | `Harness MCP` -> **`127.0.0.1`** *(opt-in LAN flags available for trusted dev LAN)* | Administrators running local coding agents + harness benchmarking. |

Use `--expose-lan-omlx`, `--expose-lan-brain`, or `--expose-lan-harness` in `setup_server.sh` **only** if trusted developer laptops on your Wi-Fi need direct access beyond `Brain Gateway` and `Open WebUI`.

---

## 2. Single Source of Truth (`~/.config/m5-local/config.json`)

Instead of managing five manual environment variables across terminals and clients, run:

```bash
./deploy/bin/choose_ports.sh --profile family-basic --write
./deploy/bin/setup_server.sh
```
*(Or in one command: `./deploy/bin/setup_server.sh --profile family-basic --auto-ports`.)*

This allocates unused random TCP ports once in `7000..17000`, persists them in `~/.config/m5-local/config.json` (`0600`), injects them into rendered `LaunchAgent` plists (including Open WebUI's `OMLX_BASE_URL` and `PERSONAL_BRAIN_URL`), and exports a sanitized non-secret `~/.config/m5-local/client-bundle.json` (`0644`) for enrolling laptops via:

```bash
./deploy/bin/m5-local-setup.sh --bundle /path/to/client-bundle.json --brain-token "<pb-user-token>"
```

---

## 3. Modular Python Installation (`pyproject.toml`)

You do not need every dependency when deploying only one component:

| Install Target | Command | Included Packages |
| :--- | :--- | :--- |
| **Personal-Brain only** | `uv pip install -e ".[brain]"` | `httpx`, `pydantic`, `mcp`, `sqlite-vec`, `uvicorn` (no `torch` or `yfinance`) |
| **Harness Lab only** | `uv pip install -e ".[harness]"` | `httpx`, `pydantic`, `mcp`, `torch` |
| **Full Appliance + Tests** | `uv pip install -e ".[dev]"` | All of `[brain,harness,market]` + `pytest` |

*(oMLX, Splash, and Open WebUI live in their own Homebrew / isolated `uv` environments.)*

---

## 4. Tested Model Lineup & 48 GB Unified Memory Budget

| Model Folder (`~/.omlx/models/`) | Quant / Draft | Wired Footprint (approx.) | Tested Context (`max_context`) | Role |
| :--- | :--- | :---: | :---: | :--- |
| `qwen4-35b-a3b-oq4e` (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) | `oQ4e` + `DFlash 2` + `qwen4_ple_ssd_offload: true`, `trust_remote_code: true` | ~25 GB | **`65,536`** *(model arch supports up to 1M)* | Primary coder, PDF RAG, text reasoning |
| `gemma-4-26b-a4b-it-4bit` (`mlx-community/gemma-4-26b-a4b-it-4bit`) | `4-bit` + `TurboQuant 4-bit` KV | ~15 GB | `65,536` | Vision / handwritten homework photos |
| `qwen3-embedding-4b-4bit` (`mlx-community/Qwen3-Embedding-4B-4bit-DWQ`) | `4-bit DWQ` | ~2.3 GB | `8,192` | Shared 2560-dim local embeddings (`Open WebUI` + `Personal-Brain`) |

### Memory Contention & LRU Eviction Behavior
- With `qwen4-35b-a3b-oq4e` (~25 GB) + `qwen3-embedding-4b-4bit` (~2.3 GB) + macOS/Open WebUI (~6–8 GB), idle wired memory sits around **34–36 GB** out of **48 GB**.
- Calling **`gemma-4-26b-a4b-it-4bit`** (~15 GB) for a homework photo pushes combined weight demand past `oMLX`'s `model_memory_limit` (`42 GB` in `deploy/configs/omlx_settings.example.json`), triggering automatic LRU eviction of Qwen4 and a **~5–15s cold reload** when switching back.

---

## 5. Environment Variables Reference

| Variable | Default | Used By | Purpose |
| :--- | :--- | :--- | :--- |
| `M5_OMLX_PORT`, `M5_BRAIN_GW_PORT`, `M5_OPENWEBUI_PORT`, `M5_PERSONAL_BRAIN_PORT`, `M5_HARNESS_MCP_PORT` | Read from `config.json` or env (no fixed defaults) | `setup_server.sh`, `m5-local-setup.sh`, Python HTTP servers | Explicit service ports (note: Harness port required only under `--profile developer`) |
| `OMLX_BASE_URL` | Built from `M5_OMLX_PORT` if set | `personal_brain`, `harness_lab`, Open WebUI plist | Upstream inference server URL (`http://127.0.0.1:$M5_OMLX_PORT/v1`) |
| `PERSONAL_BRAIN_URL` | Built from `M5_PERSONAL_BRAIN_PORT` if set | `gateway.py`, `harness_lab.mcp_server`, Open WebUI plist | Personal-Brain URL (`http://127.0.0.1:$M5_PERSONAL_BRAIN_PORT`) |
| `OMLX_API_KEY` | reads `~/.omlx/api_key` | `oMLX`, `personal_brain`, `harness_lab` | Admin/master Bearer token (never share with family users) |
| `PERSONAL_BRAIN_API_KEY` | falls back to `OMLX_API_KEY` | `personal_brain.server`, Open WebUI filter | Open WebUI LaunchAgent receives its dedicated `identity_proxy` token (`~/.omlx/owui_proxy_key`) |
| `PERSONAL_BRAIN_KEYS_FILE` | `~/.personal-brain/gateway_keys.json` | `personal_brain.server`, `personal_brain.gateway` | Role-scoped token map (`user`, `identity_proxy`, `admin`) |
| `PERSONAL_BRAIN_ALIASES_FILE` | `~/.personal-brain/user_aliases.json` | `personal_brain.server`, `personal_brain.gateway` | Validated Open WebUI UUID -> canonical username aliases |
| `PERSONAL_BRAIN_DB` | `~/.personal-brain/brain.db` | `personal_brain` | SQLite WAL + FTS5 + `sqlite-vec` database path |
| `MCP_ALLOWED_HOSTS` | `127.0.0.1:*,localhost:*,*.local:*,*.ts.net:*` | `personal_brain.server`, `harness_lab.mcp_server` | DNS-rebinding protection allowlist for Streamable HTTP MCP |
| `HARNESS_REPO_ROOT` | `~/code` | `harness_lab.mcp_server` | Parent directory where target git repos reside |
| `HARNESS_FLYWHEEL_DIR` | `<repo>/flywheel` | `harness_lab.mcp_server` | Storage for `mcp_runs.jsonl` and trace artifacts (`0700`) |
| `HARNESS_PYTHON` | `sys.executable` | `harness_lab.mcp_server`, `setup_server.sh` | Python interpreter used by sandboxed verifiers and MCP servers |
| `HARNESS_ALLOW_UNSAFE_VERIFY` | `0` (disabled) | `harness_lab.mcp_server` | Set to `1` only in trusted local admin workflows if `verify_cmd` needs shell chaining or `python -c` |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` (set by `claude-local`) | `claude-local` | Disables Anthropic telemetry/update checks for offline LAN coding |
| `COPILOT_OFFLINE` | *(optional)* | GitHub Copilot CLI | Recommended (`export COPILOT_OFFLINE=true`) if offline / preventing cloud fallback |
| `SECRET_AUDIT_EXTRA_TERMS` | empty | `scripts/secret_audit.py` | Comma-separated personal terms to verify zero leaks before `git push` |

---

## 6. Persistent macOS LaunchAgents vs. Sleep Settings

- `sudo pmset -a sleep 0 standby 0 ...` keeps the Mac mini awake once logged in and powers it back on after an outage (`autorestart 1`).
- **macOS FileVault / Login-Session Caveat:** `~/Library/LaunchAgents/*.plist` runs inside `gui/$(id -u)` — services start **after** signing into the macOS GUI session.
- LaunchAgents do NOT rely on interactive shell profiles; `setup_server.sh` bakes the effective environment variables and ports directly into each `.plist`, with `BYPASS_MODEL_ACCESS_CONTROL=False` on Open WebUI (configure per-model group permissions in Open WebUI **Admin Panel → Models / Groups**).
