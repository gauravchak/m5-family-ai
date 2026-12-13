# M5 Family AI

**A private AI server for your household, with isolated personal memory and an optional local developer workbench.**

Run open-weight models on an Apple Silicon Mac mini (`48 GB` unified memory recommended for full model profile) and access them privately over home Wi-Fi or Tailscale — zero cloud inference, isolated per-person memory, and an opt-in coding/ML harness.

> [!IMPORTANT]
> **Read [SECURITY.md](SECURITY.md) before exposing services beyond localhost:**
> The default **`family-basic`** profile exposes only authenticated **`Open WebUI`** and **`Brain Gateway`** on LAN while keeping `oMLX`, `Personal-Brain`, and `Harness MCP` off or bound to `127.0.0.1`. Remote code-execution MCP (`m5-local-harness`) is **Admin-Only** and disabled unless you opt into `--profile developer`.

---

## Choose Your Product / Installation Mode

1. **[Family AI Appliance (`--profile family-basic`, Recommended Start)](docs/HOMEWORK_AND_FAMILY_GUIDE.md)**
   Private multi-user browser & iPhone chat, handwritten homework photo tutoring (`gemma-4-26b-a4b-it-4bit`), PDF textbook RAG (`qwen4-35b-a3b-oq4e` + `qwen3-embedding-4b-4bit`), optional web search & live market quotes, and per-person memory.
2. **[Personal-Brain (`uv pip install -e ".[brain]"`)](docs/CONFIGURATION.md)**
   Standalone isolated cognitive memory engine (`SQLite WAL + FTS5 + sqlite-vec + Bi-Temporal Entity Graph + Sleep-Time Dreamer`) with 3 role tiers (`user`, `identity_proxy`, `admin`) across Open WebUI, OpenCode, Antigravity, and Copilot.
3. **[Harness Lab & Offline Coding CLIs (`--profile developer`, `uv pip install -e ".[harness]"`)](docs/HARNESS_OPTIMIZATION.md)**
   Dual-mode `claude-local` and `opencode-local` wrappers (cloud defaults untouched) plus an MCP-exposed coding/ML evaluation harness inside disposable `git worktree` sandboxes.

---

## Quickstart (`family-basic`, ~15 Minutes After Model Download)

Full guided agent prompt (paste into **Antigravity** or **Claude Code**): **[docs/AGENT_SETUP_PROMPT.md](docs/AGENT_SETUP_PROMPT.md)**.

### 1. Prerequisites & Sleep Settings
```bash
xcode-select --install 2>/dev/null || true
brew install git uv
uv tool install huggingface-hub   # provides the `hf` CLI
brew install jundot/omlx/omlx incoai/tap/splash

# Keep Mac mini awake while logged in (note: LaunchAgents start after GUI login)
sudo pmset -a sleep 0 standby 0 hibernatemode 0 disksleep 0 displaysleep 10 autorestart 1 womp 1 tcpkeepalive 1
```

### 2. Clone & Download Verified Models (~50 GB one-time)
```bash
git clone https://github.com/<REPO_OWNER>/m5-family-ai.git ~/code/m5-family-ai
cd ~/code/m5-family-ai
./deploy/bin/download_models.sh
```

### 3. Install Isolated Python Environments
```bash
# Core workbench (`[brain]` alone skips torch/yfinance; `[dev]` installs everything + pytest)
uv venv ~/py313base --python 3.13 --seed
uv pip install --python ~/py313base/bin/python -e ".[dev]"

# Isolated Open WebUI venv (includes yfinance + curl_cffi for Market Data tool)
mkdir -p ~/open-webui/data ~/open-webui/logs
uv venv ~/open-webui/.venv --python 3.12 --seed
uv pip install --python ~/open-webui/.venv/bin/python "open-webui>=0.6,<0.8" yfinance curl_cffi
```

### 4. Bootstrap `family-basic` Services & Verify Listeners
`setup_server.sh` allocates 5 free ports once (`~/.config/m5-local/config.json`, `0600`), generates scoped keys (`~/.omlx/api_key` + Open WebUI's `identity_proxy` credential), renders hardened `LaunchAgent` plists (`BYPASS_MODEL_ACCESS_CONTROL=False`, internal services bound to `127.0.0.1`), and writes a sanitized `~/.config/m5-local/client-bundle.json`.

```bash
HARNESS_PYTHON=~/py313base/bin/python ./deploy/bin/setup_server.sh --profile family-basic --auto-ports

# Add scoped household user tokens to ~/.personal-brain/gateway_keys.json BEFORE starting (see deploy/configs/gateway_keys.example.json)

# Start family-basic LaunchAgents (omits harness-mcp)
UID_NUM="$(id -u)"
for s in omlx personal-brain brain-gateway open-webui; do
  launchctl bootout "gui/${UID_NUM}/com.local.${s}" 2>/dev/null || true
  launchctl bootstrap "gui/${UID_NUM}" "$HOME/Library/LaunchAgents/com.local.${s}.plist"
done

# Confirm loopback vs LAN listening bindings
lsof -nP -iTCP -sTCP:LISTEN
```

---

## Family Portal, Homework Help & Smartphone (iOS)

- **Browser Portal:** Open `http://<YOUR_MAC_HOST>.local:<OPENWEBUI_PORT>` on your home Wi-Fi, create the Admin user, add family accounts under **Admin Panel → Users**, configure explicit model permissions (since `BYPASS_MODEL_ACCESS_CONTROL=False`), and install extensions from `deploy/openwebui/` (`personal_intelligence_filter.py`, `qwen4_deep_think_pipe.py`, `market_data_tool.py`). Note `setup_server.sh` already injects `PERSONAL_BRAIN_URL`, `OMLX_BASE_URL`, and Open WebUI's `identity_proxy` key into the LaunchAgent environment.
- **Homework Walkthroughs (Image + PDF + Socratic Tutor):** See **[docs/HOMEWORK_AND_FAMILY_GUIDE.md](docs/HOMEWORK_AND_FAMILY_GUIDE.md)**.
- **iPhone / iPad:**
  - **Safari PWA:** Visit `http://<YOUR_MAC_HOST>.local:<OPENWEBUI_PORT>` → **Share → Add to Home Screen** (Photo Library upload and PDF `#` RAG work over LAN HTTP; live mic/WebRTC camera `getUserMedia()` requires HTTPS).
  - **Native iOS Clients & HTTPS:** Use **Conduit** or **Open MobileUI** with **Tailscale**:
    ```bash
    tailscale serve --bg "$M5_OPENWEBUI_PORT"   # https://<YOUR_MAC_HOST>.<tailnet>.ts.net -> http://127.0.0.1:$M5_OPENWEBUI_PORT
    ```

---

## Enrolling Client Laptops & Dual-Mode CLIs (`claude-local` / `opencode-local`)

We keep cloud `claude` and `opencode` **untouched**, while providing least-privilege enrollment via `m5-local-setup.sh` (copy the repo's `deploy/bin/` scripts directly onto client laptops, passing your sanitized `~/.config/m5-local/client-bundle.json` and ONLY the credentials that user needs):

```bash
# Family / Brain-only user (OpenCode + Brain Gateway; never gets oMLX master or Harness admin keys)
./deploy/bin/m5-local-setup.sh --bundle client-bundle.json --brain-token "<pb-user-token>"
opencode-local run "Reply OK"

# Admin Developer (add oMLX key for claude-local, and opt-in Harness token only on admin machine)
./deploy/bin/m5-local-setup.sh \
  --bundle client-bundle.json \
  --brain-token "<pb-user-token>" \
  --omlx-token "<omlx-key>" \
  --harness-token "<admin-harness-token>" \
  --harness-port "<M5_HARNESS_MCP_PORT>"
claude-local -p "Reply OK"
```

- **Antigravity (`agy`) & Copilot CLI:** Use [deploy/configs/mcp_config.example.json](deploy/configs/mcp_config.example.json) or [deploy/configs/copilot_mcp-config.example.json](deploy/configs/copilot_mcp-config.example.json) (remember both send outer orchestrator prompts to cloud Gemini/GitHub unless using offline settings; keep `m5-local-harness` bound to `127.0.0.1` unless explicitly opting into LAN).

---

## Harness Benchmarking & Deep Reference

- **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)** — `config.json` schema, modular `pyproject.toml` extras, 48 GB RAM eviction behavior, and complete env var table.
- **[docs/HARNESS_OPTIMIZATION.md](docs/HARNESS_OPTIMIZATION.md)** — Running `--dry-check`, A/B comparing harnesses, and adding private repo tasks in `tasks/custom_tasks.py` *(worktrees evaluate committed `HEAD` snapshots)*.
- **Safety & Verification:** Run `python scripts/secret_audit.py` and `pytest -v` before pushing changes.

---

## Periodic Usage Checks & Future Expansion Options

Keep the core stack minimal (`SQLite WAL + FTS5 + sqlite-vec` and `ripgrep`) until real household/developer usage crosses clear thresholds:

1. **Cold Search / Multi-Repo Indexing (`infino-ai/infino` & `supergrep`):**
   - **Today (Keep Off):** `Personal-Brain` needs transactional bi-temporal updates (`valid_to`, `utility_count`) across modest per-user databases, and `harness_lab` uses fast in-repo `ripgrep` + AST outlines. Adding Parquet indexing or an `npx` MCP package adds runtime dependencies with little gain at small scale.
   - **When to Re-Evaluate:** Check quarterly whether (a) cold PDF/document/trace archives exceed ~`50k+` chunks, (b) coding agents routinely work across huge multi-repo trees where exploration turns fail, or (c) `Personal-Brain` p95 recall slows past `250 ms`. If triggered, keep embeddings local via `qwen3-embedding-4b-4bit`, pin versions offline, and run `supergrep` read-only on disk rather than cloud targets.
2. **Consent-Gated Family History & Future RL / Post-Training Flywheel:**
   - **Goal:** Currently, `Personal-Brain` retains short episode summaries (`episodes`) and `harness_lab` logs coding traces (`flywheel/`). To train custom LoRAs or run DPO/RL post-training later, we should preserve **full opt-in trajectories** safely (system + recalled context, assistant `<think>` / response, tool outputs, latency, and **implicit preference signals** such as Open WebUI thumbs-up/down, "Regenerate" retries, and follow-up corrections).
   - **Non-Negotiable Safety Guardrails Before Enabling:**
     - Explicit **per-user opt-in** (`consent_for_training`) plus a per-chat incognito bypass (`X-No-Log: 1`).
     - Strict per-user on-disk segregation (`~/.personal-brain/trajectories/<user_id>/`, `0700`/`0600`, write-only, never exposed over LAN).
     - Automated secret redaction + "Right to Forget" purge coupled to memory deletion.
   - See [docs/HARNESS_OPTIMIZATION.md](docs/HARNESS_OPTIMIZATION.md#L93) for metrics to track and future RL curation notes.
