# M5 Family AI — Privacy-Safe Home Intelligence & Local Coding Appliance

Turn a 48 GB Apple Silicon Mac mini (M4/M5 Pro or Max) into a **home AI & local coding appliance** serving your household over LAN Wi-Fi:

- **Private Family Chat & Homework Help (`Open WebUI`)** — Invite-only accounts (`WEBUI_AUTH=True`), photo/screenshot tutoring (`gemma-4-26b-a4b-it-4bit`), long-context PDF textbook RAG (`qwen4-35b-a3b-oq4e` with `65,536` tested context + `qwen3-embedding-4b-4bit`), and optional DuckDuckGo web search + live market data.
- **Isolated Per-User Personal Intelligence (`Personal-Brain` & `Brain Gateway`)** — Local cognitive memory (`SQLite WAL + FTS5 + sqlite-vec + Bi-Temporal Entity Graph + Sleep-Time Dreamer`) with **server-enforced `Principal` isolation** so scoped `pb-...` user tokens can never read or modify another family member's memory.
- **100%-Offline Local Coding & Agent Harness (`oMLX` & `Harness MCP`)** — Dual-mode `claude-local` and `opencode-local` wrappers (cloud by default, local M5 Pro when offline) plus an **admin-only** MCP-exposed coding/ML harness you can benchmark and optimize on your own repos.

> [!IMPORTANT]
> **Configurable Ports, Security & Code-vs-Data Separation:**
> - **Zero hardcoded service ports:** Every service port is configured via environment variables (`M5_OMLX_PORT`, `M5_BRAIN_GW_PORT`, `M5_OPENWEBUI_PORT`, `M5_HARNESS_MCP_PORT`, `M5_PERSONAL_BRAIN_PORT`). Run **`./deploy/bin/choose_ports.sh`** during setup to allocate 5 free random ports in `7000..17000`.
> - See **[SECURITY.md](SECURITY.md)** before exposing services beyond localhost: **`m5-local-harness` (`$M5_HARNESS_MCP_PORT`) executes arbitrary code under its host OS user and is Admin-Only** (disabled in **`Family Basic`**; run under a dedicated unprivileged OS user/VM or localhost-only).
> - See **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)** for **`Family Basic`** vs **`Family + Developer`** profiles, environment variables, 48 GB RAM eviction behavior, and explicit outbound-network disclosures.
> - Every script and Python module in this repo is 100% generic. Keys, family tokens, `brain.db`, Open WebUI data, plists, and custom benchmarks live strictly outside git and are verified by `scripts/secret_audit.py`.

---

## Service & Port Map

| Port Env Var | Service | Audience & Auth Model | Guide / Entrypoint |
| :--- | :--- | :--- | :--- |
| **`$M5_OMLX_PORT`** | **`oMLX` + `Splash 1.8.0`** | Local apps & trusted dev tools (`~/.omlx/api_key`) | `deploy/configs/omlx_*.example.json` |
| **`$M5_BRAIN_GW_PORT`** | **`Brain Gateway`** | Family & dev OpenAI clients (`gateway_keys.json` scoped `pb-...` tokens; fail-closed `503` if unconfigured) | `python -m personal_brain.gateway` |
| **`$M5_OPENWEBUI_PORT`** | **`Open WebUI`** | Household browser portal (`WEBUI_AUTH=True`, vision + PDF RAG, custom Socratic tutor & tools) | `docs/HOMEWORK_AND_FAMILY_GUIDE.md` |
| **`$M5_HARNESS_MCP_PORT`** | **`m5-local-harness` MCP** | **Admin-Only** developer coder & diff reviewer (defaults to `127.0.0.1`; `shell=False` allowlisted verifier) | `python -m harness_lab.mcp_server` |
| **`$M5_PERSONAL_BRAIN_PORT`** | **`Personal-Brain`** | Scoped per-user MCP + REST memory engine (`brain_recall`, `brain_retain`, `brain_reflect`, `brain_profile`, `brain_consolidate`, `brain_status`) | `python -m personal_brain.server` |

---

## Option 1: Have Your AI Agent (`Antigravity` or `Claude Code`) Set Everything Up

This repository is structured so an AI coding agent can inspect it and automate both your Mac mini server and client laptops:

1. Clone this repository on your Mac mini (and optionally on your laptop).
2. Open [docs/AGENT_SETUP_PROMPT.md](docs/AGENT_SETUP_PROMPT.md), set `SERVER Mac mini` or `CLIENT Laptop` and your `<YOUR_MAC_HOST>.local` mDNS hostname, and paste it directly into **Antigravity (`agy`)** or **Claude Code**.

---

## Option 2: Manual Setup on the Mac mini Server

### 1. Prerequisites, Hostname & Sleep Settings
```bash
# Install Xcode Command Line Tools + Homebrew basics if not already present
xcode-select --install 2>/dev/null || true
brew install git uv
uv tool install huggingface-hub   # provides the `hf` CLI used below

# Find your mDNS hostname for LAN access (e.g., Home-Mac.local)
scutil --get LocalHostName

# Keep the Mac mini awake once logged in & auto-reboot on power loss
sudo pmset -a sleep 0 standby 0 hibernatemode 0 disksleep 0 displaysleep 10 autorestart 1 womp 1 tcpkeepalive 1
```

> [!NOTE]
> **macOS LaunchAgent Login-Session Caveat:** `~/Library/LaunchAgents/*.plist` runs inside your logged-in `gui/$(id -u)` session. Under FileVault or after a cold reboot, services start **after** you log into macOS at least once (only enable Automatic Login if physical access to the Mac mini is trusted).

### 2. Install `oMLX` + `Splash` and Download the Core Models
1. Install the `oMLX` CLI (`brew install jundot/omlx/omlx` or the oMLX app bundle) and Inco AI `Splash` (`brew install incoai/tap/splash`). Verify `command -v omlx && command -v splash`.
2. Download the verified MLX models into `~/.omlx/models/` using the included script (`trust_remote_code: true` is preconfigured in `deploy/configs/omlx_model_settings.example.json`):
   ```bash
   ./deploy/bin/download_models.sh
   ```
   This pulls:
   - `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` -> `~/.omlx/models/qwen4-35b-a3b-oq4e` (~35 GB disk, ~25 GB wired RAM with `Splash 1.8.0` + `qwen4_ple_ssd_offload: true`, `65,536` tested context / 1M architecture).
   - `RadixArk/Qwen4-35B-A3B-Dflash2` -> `~/.omlx/models/qwen4-35b-a3b-dflash2` (speculative draft head).
   - `mlx-community/gemma-4-26b-a4b-it-4bit` -> `~/.omlx/models/gemma-4-26b-a4b-it-4bit` (multimodal vision for homework photos, `TurboQuant 4-bit` KV).
   - `mlx-community/Qwen3-Embedding-4B-4bit-DWQ` -> `~/.omlx/models/qwen3-embedding-4b-4bit` (shared 2560-dim local embeddings).
   *(See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for 48 GB memory contention & LRU eviction details when switching between Gemma-4 Vision and Qwen4.)*

### 3. Install Python Environment (`uv`) + `Open WebUI`
Keep `m5-family-ai` cleanly isolated from `open-webui`'s locked dependencies (pin `open-webui` to a known-good version after reviewing its release notes before upgrading):

```bash
# 1. Core workbench for personal_brain + harness_lab
cd ~/code/m5-family-ai
uv venv ~/py313base --python 3.13 --seed
uv pip install --python ~/py313base/bin/python -e ".[dev]"

# 2. Isolated Open WebUI venv (includes yfinance + curl_cffi for the Market Data tool)
mkdir -p ~/open-webui/data ~/open-webui/logs
uv venv ~/open-webui/.venv --python 3.12 --seed
uv pip install --python ~/open-webui/.venv/bin/python "open-webui>=0.6,<0.8" yfinance curl_cffi
```

### 4. Choose Free Ports, Bootstrap Keys, LaunchAgents & Multi-User CLI Wrappers

First allocate 5 unused random ports in `7000..17000` (or export your own chosen `M5_*_PORT` environment variables):

```bash
# Pick 5 free ports, review them, save to ~/.config/m5-local/ports.env (chmod 600), and export them
./deploy/bin/choose_ports.sh
source ~/.config/m5-local/ports.env

HARNESS_PYTHON=~/py313base/bin/python ./deploy/bin/setup_server.sh
```
`setup_server.sh` fails closed unless all 5 port variables are set and distinct. It resolves exact `omlx`, `splash`, and `open-webui` paths dynamically, generates `~/.omlx/api_key` (`0600`), renders `~/.omlx/settings.json` + `model_settings.json` (if missing), renders and `plutil -lint` checks LaunchAgent `.plist`s into `~/Library/LaunchAgents/`, sets `0700` permissions on data/log dirs, and installs `claude-local`, `opencode-local`, and `/Users/Shared/m5-local-setup.sh`.

Configure per-user Brain Gateway tokens in `~/.personal-brain/gateway_keys.json` (`deploy/configs/gateway_keys.example.json`) and any admin Open WebUI UUID alias in `~/.personal-brain/user_aliases.json` (`deploy/configs/user_aliases.example.json`) **before** starting the daemons (if you edit them later, restart with `launchctl kickstart -k gui/$(id -u)/com.local.personal-brain`):

```bash
# Start Family Basic services (omit harness-mcp unless Admin-Only coding MCP is needed)
UID_NUM="$(id -u)"
for s in omlx personal-brain brain-gateway open-webui harness-mcp; do
  launchctl bootout "gui/${UID_NUM}/com.local.${s}" 2>/dev/null || true
  launchctl bootstrap "gui/${UID_NUM}" "$HOME/Library/LaunchAgents/com.local.${s}.plist"
done

# Verify all 5 configured ports
OMLX_KEY="$(tr -d '\r\n' < ~/.omlx/api_key)"
curl -sf -H "Authorization: Bearer $OMLX_KEY" "http://127.0.0.1:${M5_OMLX_PORT}/v1/models" >/dev/null && echo "oMLX OK"
curl -sf "http://127.0.0.1:${M5_BRAIN_GW_PORT}/health" && echo ""
curl -sf "http://127.0.0.1:${M5_OPENWEBUI_PORT}/health" && echo ""
curl -sf "http://127.0.0.1:${M5_HARNESS_MCP_PORT}/health" && echo ""
curl -sf "http://127.0.0.1:${M5_PERSONAL_BRAIN_PORT}/health" && echo ""
```

> **Optional Env Vars:** Set `HARNESS_REPO_ROOT` (defaults to `~/code`) if your local git repos live outside `~/code`, and `HARNESS_FLYWHEEL_DIR` (defaults to `<repo>/flywheel`) if running separately. Full table in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

---

## Family Chat (`Open WebUI`), Personal Intelligence & Homework Help (PDF + Image)

1. Open `http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>` from any browser on your Wi-Fi and create the first Admin account.
2. Add family accounts via **Admin Panel → Users → `+` Add User** (signup stays locked by default so random guests cannot self-register).
3. Install the extensions from `deploy/openwebui/` inside **Workspace → Functions / Tools**:
   - `personal_intelligence_filter.py` (connects Open WebUI users to `Personal-Brain` cleanly per user UUID; set `brain_url` and `brain_api_key` in Valves if needed)
   - `qwen4_deep_think_pipe.py` (Multi-Pass Answer Refinement pipe; set `BASE_URL` and optional `OMLX_API_KEY` Valve)
   - `market_data_tool.py` (free `yfinance` + FRED quotes)
4. Configure per-user Brain Gateway tokens in `~/.personal-brain/gateway_keys.json` (template: `deploy/configs/gateway_keys.example.json`) and optional admin UUID alias in `~/.personal-brain/user_aliases.json` (`deploy/configs/user_aliases.example.json`).

### Quick Homework Example (See [docs/HOMEWORK_AND_FAMILY_GUIDE.md](docs/HOMEWORK_AND_FAMILY_GUIDE.md) for Full Walkthrough)
- **Image / Photo Help:** Switch model to **`gemma-4-26b-a4b-it-4bit`**, click **`+`** to attach a photo/screenshot of a handwritten math problem or diagram, and ask: *"Don't give the answer — point out the first step where my work goes wrong and give one small hint."*
- **PDF Textbook / Worksheet Help:** Switch model to **`qwen4-35b-a3b-oq4e`**, drag a PDF into the chat box (or save a folder under **Workspace → Knowledge** and type `#UnitName`), and ask for a step-by-step quiz or rubric review.

---

## Smartphone Access (iPhone / iPad via Open WebUI Apps & PWA)

Open WebUI (`$M5_OPENWEBUI_PORT`) works cleanly from iOS on your home Wi-Fi in two ways:

1. **Zero-Install Safari PWA (Recommended First):**
   - Open `http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>` in iOS Safari → tap **Share** → **Add to Home Screen**.
   - Photo-library image upload (`+` → Choose Photo), PDF `#` RAG, isolated accounts, and `Personal-Brain` memory work over LAN HTTP.
   - *(Browser Security Note: iOS Safari blocks live microphone / WebRTC camera streaming `getUserMedia()` on plain HTTP — upload a photo from the Photos app over HTTP, or enable Tailscale HTTPS below for live mic/camera.)*
2. **Native iOS App Store Clients for Open WebUI (ChatGPT / Gemini Feel):**
   - **Conduit** (open-source Flutter client on the iOS App Store) — connects directly to **Open WebUI** (`<M5_OPENWEBUI_PORT>`, streaming, LaTeX/Markdown, web search, attachments, Keychain login).
   - **Open MobileUI** (open-source React Native client on the App Store) — purpose-built native UI for self-hosted Open WebUI servers.
   - **iOS HTTPS / Away-From-Home Setup:** Native iOS apps often enforce App Transport Security (ATS) over plain HTTP. To terminate real TLS privately for household devices (and unlock live Safari mic/camera), run **Tailscale**:
     ```bash
     tailscale serve --bg "$M5_OPENWEBUI_PORT"
     # Exposes https://<YOUR_MAC_HOST>.<tailnet>.ts.net -> http://127.0.0.1:$M5_OPENWEBUI_PORT
     ```

---

## Setting Up & Testing MCP Servers From Other Computers (`Antigravity` & `Copilot CLI`)

> [!NOTE]
> **Cloud Orchestrator Notice:** Both Antigravity (`agy`) and GitHub Copilot CLI send their outer planning prompts to Google/GitHub cloud even while calling local MCP tools or BYOK `oMLX`. Use **`claude-local`** / **`opencode-local`** when you want **100% offline, zero-egress** coding, and only share scoped `pb-...` tokens (for `Personal-Brain` + `Brain Gateway`) with non-admin users. For Copilot CLI, set `export COPILOT_OFFLINE=true` where supported to block accidental cloud fallback.

On any second laptop on your home Wi-Fi (replacing `<YOUR_MAC_HOST>.local`, your chosen `<M5_*_PORT>` values, and `<SCOPED_OR_ADMIN_TOKEN>`):

### 1. Antigravity (`agy`)
Place `deploy/configs/mcp_config.example.json` into **`~/.gemini/config/mcp_config.json`** (use a scoped `pb-...` token for `personal-brain` alone on family machines; only include `m5-local-harness` on trusted **Admin** laptops):
```json
{
  "mcpServers": {
    "personal-brain": {
      "serverUrl": "http://<YOUR_MAC_HOST>.local:<M5_PERSONAL_BRAIN_PORT>/mcp",
      "headers": { "Authorization": "Bearer <PB_USER_TOKEN_OR_ADMIN_KEY>" }
    },
    "m5-local-harness": {
      "serverUrl": "http://<YOUR_MAC_HOST>.local:<M5_HARNESS_MCP_PORT>/mcp",
      "headers": { "Authorization": "Bearer <ADMIN_OMLX_API_KEY>" }
    }
  }
}
```
Restart `agy`, run `/mcp` to confirm connected tools, and test:
- *"Call `brain_status` to verify Personal-Brain connectivity."*
- *(Admin only)* *"Call `local_stack_status` and `local_quick_ask` asking `Reply with REMOTE_OK`."*

### 2. GitHub Copilot CLI (`copilot`)
1. Copy `deploy/configs/copilot_providers.example.json` → **`~/.copilot/providers.json`** (replacing `<M5_OMLX_PORT>`, admin dev machine).
2. Copy `deploy/configs/copilot_mcp-config.example.json` → **`~/.copilot/mcp-config.json`** (replacing `<M5_HARNESS_MCP_PORT>` and `<M5_PERSONAL_BRAIN_PORT>`).
3. Start `copilot`, run `/mcp` to verify `m5-local-harness` and `personal-brain` are connected, select `m5-pro-omlx/qwen4-35b-a3b-oq4e` via `/model`, and test:
   - *"Call `local_stack_status`, then call `brain_status`."*

---

## Dual-Mode Terminal Coding: `claude-local` & `opencode-local` (100% Offline Ready)

We deliberately keep plain `claude` and plain `opencode` **untouched** for cloud orchestration when you're online, while exposing two clean local-only commands:

| Command | Endpoint | Behavior |
| :--- | :--- | :--- |
| `claude` | Anthropic Cloud | Default external setup (untouched) |
| `claude-local` | `http://<HOST>:$M5_OMLX_PORT` | Sets `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL=qwen4-35b-a3b-oq4e`, **`ANTHROPIC_SMALL_FAST_MODEL=qwen4-35b-a3b-oq4e`** (prevents Haiku sub-calls from evicting Qwen4), `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, and `--mcp-config ~/.config/m5-local/mcp.json` |
| `opencode` | External Providers | Default global `~/.config/opencode` (untouched) |
| `opencode-local` | `http://<HOST>:$M5_BRAIN_GW_PORT/v1` | Uses `OPENCODE_CONFIG=~/.config/m5-local/opencode.json` + `--standalone` (OpenCode v2 `providers` + `mcp.servers` schema), injecting isolated per-user `Personal-Brain` memory via your scoped `pb-...` token |

### Onboard Another User or Client Laptop in One Command
```bash
# Student / Brain-Gateway-only user (OpenCode + isolated Personal-Brain, no master key shared)
/Users/Shared/m5-local-setup.sh --brain-token "<pb-user-token>" --gateway-port "$M5_BRAIN_GW_PORT" --host <YOUR_MAC_HOST>.local
opencode-local run "Reply OK"

# Full Developer user (OpenCode + Claude Code + MCP)
/Users/Shared/m5-local-setup.sh \
  --brain-token "<pb-user-token>" --omlx-token "<omlx-key>" \
  --omlx-port "$M5_OMLX_PORT" --gateway-port "$M5_BRAIN_GW_PORT" \
  --harness-port "$M5_HARNESS_MCP_PORT" --brain-port "$M5_PERSONAL_BRAIN_PORT" \
  --host <YOUR_MAC_HOST>.local
claude-local -p "Reply OK"
```
On client laptops over Wi-Fi, install `brew install opencode` and `brew install --cask claude-code`, copy `deploy/bin/claude-local`, `deploy/bin/opencode-local`, and `deploy/bin/m5-local-setup.sh` (or run `setup_server.sh`), and pass `--host <YOUR_MAC_HOST>.local` and your server's configured ports.

---

## Iterating & Optimizing the Harness for Your Own Setup

Full guide: [docs/HARNESS_OPTIMIZATION.md](docs/HARNESS_OPTIMIZATION.md).

1. **Dry-check the public + research tasks:**
   ```bash
   python -m harness_lab.runner --dry-check
   ```
2. **A/B compare harnesses (`harness_v0` vs. `harness_v1`):**
   ```bash
   python -m harness_lab.runner --harness harness_lab.harness_v0 --model qwen4-35b-a3b-oq4e --concurrency 2 --run-id ab_v0
   python -m harness_lab.runner --harness harness_lab.harness_v1 --model qwen4-35b-a3b-oq4e --thinking-budget 1536 --concurrency 2 --run-id ab_v1
   ```
3. **Add your own repo tasks safely (never checked in):** Copy `tasks/custom_tasks.example.py` → `tasks/custom_tasks.py` (gitignored), inspect `runs/<run_id>/dev/...` failure traces, tune guards or `--thinking-budget` / `--k 3` Best-of-3, and verify on `--split heldout`. *(Note: `git worktree` sandboxes check out `HEAD` commits only — commit target repo changes before evaluating them, and use `python -m harness_lab.runner --overwrite` if intentionally reusing a `--run-id`.)*

---

## Verification & Secret Safety Check

Before committing or pushing any changes:
```bash
python scripts/secret_audit.py
pytest -q
```
