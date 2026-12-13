# Security & Threat Model (`M5 Family AI`)

This repository is designed for a **trusted household LAN**, **not** multi-tenant public internet hosting. Understanding the exact trust boundaries prevents accidental secret leaks or unintended remote command execution.

---

## 1. Service & Port Trust Matrix

| Env Var | Service | Intended Audience | Credential Tier | Risk Profile |
| :--- | :--- | :--- | :--- | :--- |
| **`M5_OMLX_PORT`** | `oMLX` + `Splash` | Local apps & trusted dev tools | Admin / Master (`~/.omlx/api_key`) | Compute + model-eviction DoS; no shell exec |
| **`M5_BRAIN_GW_PORT`** | `Brain Gateway` | Household & dev OpenAI clients (`opencode-local`) | **Scoped User Tokens** (`pb-...` in `gateway_keys.json`) | Server-side scoped to a single `user_id`; cannot read/write other users |
| **`M5_OPENWEBUI_PORT`** | `Open WebUI` | Household browser & mobile users | Invite-only Open WebUI accounts (`WEBUI_AUTH=True`) | Application-level isolation; passes logged-in user UUID to `Personal-Brain` |
| **`M5_HARNESS_MCP_PORT`** | `m5-local-harness` MCP | **Admin Developer ONLY** | Admin / Master (`~/.omlx/api_key`) | **HIGH: executes `run_shell` & Python test commands under the host OS user** |
| **`M5_PERSONAL_BRAIN_PORT`** | `Personal-Brain` | Internal + scoped MCP clients | **Scoped User Tokens** (or Admin key) | Fail-closed auth; enforces server-side `Principal` isolation |

*(No default ports are hardcoded in the repository; run `./deploy/bin/choose_ports.sh` during setup to pick 5 unused random ports in `7000..17000`. Note: non-default ports avoid collisions and blind scans, NOT targeted LAN port scanning — keep fail-closed auth and `127.0.0.1` binding enabled.)*

> [!WARNING]
> **`m5-local-harness` (`$M5_HARNESS_MCP_PORT`) Is Admin-Only — Never Share With Family or Guests:**
> A `git worktree` keeps repository edits reversible and isolated from uncommitted working changes, **but it is NOT an OS security sandbox**. Any MCP client holding the Harness MCP Bearer token can instruct `local_solve_subtask` or `local_quick_ask` tools to read `~/.ssh`, keys, databases, or run arbitrary commands as the macOS account running `com.local.harness-mcp`.
> - Bind `$M5_HARNESS_MCP_PORT` to `127.0.0.1` (default when starting `python -m harness_lab.mcp_server --transport streamable-http`) unless you explicitly connect from a trusted developer laptop you control.
> - For stronger defense-in-depth, run `harness-mcp` under a **dedicated unprivileged macOS user** or inside a Linux/macOS VM (e.g., OrbStack) with access only to target workspaces.
> - Keep `HARNESS_ALLOW_UNSAFE_VERIFY` unset (`0`); verifier commands default to an allowlist (`pytest`, `python`, `python3`, `ruff`, `uv`) executed with `shell=False` and no shell chaining operators.

---

## 2. Authentication & Identity Isolation (`Brain Gateway`, `Harness MCP`, `Personal-Brain`)

### Fail-Closed Defaults
- **`personal_brain.gateway`**, **`personal_brain.server`**, and **`harness_lab.mcp_server`** all **fail closed** (`HTTP 503 authentication_not_configured`) if started without configured keys, and require explicit port configuration (`choose_ports.sh`).
- Empty or missing keys **never** grant open access unless an explicit testing flag is passed in unit tests.
- Unauthenticated `/health` endpoints return minimal `{"status": "ok", ...}` metadata without leaking active usernames, memory counts, or filesystem paths.

### Server-Side `Principal` Enforcement (`Personal-Brain`)
Do **not** distribute the `~/.omlx/api_key` master token to kids, roommates, or non-admin OpenCode clients. Instead, create per-person scoped tokens in `~/.personal-brain/gateway_keys.json` (see `deploy/configs/gateway_keys.example.json`):

```json
{
  "tokens": {
    "pb-alice-replace-me": { "user_id": "alice", "label": "Alice" },
    "pb-bob-replace-me":   { "user_id": "bob",   "label": "Bob" }
  }
}
```

- When a client connects with `Bearer pb-alice-...`, the server binds `Principal(user_id="alice", is_admin=False)` on the request context.
- Even if a prompt or MCP tool call passes `user_id="bob"` to `brain_recall`, `brain_retain`, `brain_profile`, `brain_reflect`, `brain_forget_or_supersede`, `brain_consolidate`, or `/api/v1/*` REST endpoints, `Personal-Brain` rejects the cross-user access (`PermissionError` / `HTTP 403`).
- Only holders of the master token (`~/.omlx/api_key` / `PERSONAL_BRAIN_API_KEY`) hold `is_admin=True` (needed by Open WebUI's server-side `personal_intelligence_filter.py`, which routes messages on behalf of each logged-in Open WebUI UUID).

### DNS Rebinding Protection
Both MCP HTTP servers (`m5-local-harness` and `personal-brain`) enable `TransportSecuritySettings(enable_dns_rebinding_protection=True)` using `MCP_ALLOWED_HOSTS` (defaulting to `127.0.0.1:*,localhost:*,*.local:*,*.ts.net:*`).

---

## 3. LAN HTTP vs. Encrypted Transport (TLS / Tailscale)

- Plain HTTP over LAN Wi-Fi (`http://<YOUR_MAC_HOST>.local:<PORT>`) is unencrypted on the local wireless segment. On a WPA2/WPA3 home network with trusted devices this is convenient, **but** any passive sniffer on untrusted/guest Wi-Fi could observe Bearer tokens or messages.
- For **encrypted TLS**, remote access away from home, or **iOS App / Safari mic & live camera (`getUserMedia`)**, use **Tailscale**:
  ```bash
  tailscale serve --bg "$M5_OPENWEBUI_PORT"
  ```
  This terminates TLS at Tailscale (`https://<YOUR_MAC_HOST>.<tailnet>.ts.net`) and forwards locally to HTTP `localhost:$M5_OPENWEBUI_PORT`. Do **not** expose any of these ports via router port-forwarding to the public internet.

---

## 4. Outbound Network & Telemetry Disclosure

Core local model inference (`oMLX`), memory storage (`Personal-Brain`), gateway proxying (`Brain Gateway`), and local Open WebUI chat (`WEBUI_AUTH=True`, `ENABLE_COMMUNITY_SHARING=False`, `SCARF_NO_ANALYTICS=True`, `DO_NOT_TRACK=true`) **do not phone home**.

However, **optional integrations make outbound requests when explicitly invoked or enabled**:

| Component | Destination | When Traffic Leaves Your LAN | How to Keep 100% Offline |
| :--- | :--- | :--- | :--- |
| **Open WebUI Web Search** | DuckDuckGo | Only when a user enables/triggers Web Search on a prompt | Set `ENABLE_WEB_SEARCH=false` in `com.local.open-webui.plist` or toggle off in UI |
| **Market Data Tool** (`market_data_tool.py`) | Yahoo Finance (`yfinance`), St. Louis Fed (`fred.stlouisfed.org`) | Only when a user calls `get_market_snapshot`, `get_ticker_quote`, or `get_fred_macro` | Disable the tool in Open WebUI Workspace -> Tools |
| **Antigravity (`agy`) / Copilot CLI** | Google Gemini / GitHub Copilot cloud | External cloud orchestrator runs prompts online even when calling local MCP tools (and BYOK in Copilot) | Use **`claude-local`** / **`opencode-local`** for offline coding; in Copilot CLI set `COPILOT_OFFLINE=true` (when supported) or omit cloud tools |
| **Claude Code (`claude-local`)** | None (`M5_OMLX_PORT` only) | Uses `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` | Already offline-ready on LAN |
| **OpenCode (`opencode-local`)** | None (`M5_BRAIN_GW_PORT` only) | Connects strictly to `m5-local` provider | Already offline-ready on LAN |
