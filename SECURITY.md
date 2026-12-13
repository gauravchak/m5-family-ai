# Security & Threat Model (`M5 Family AI`)

This repository is designed for a **trusted household LAN**, **not** public multi-tenant internet hosting. Understanding the exact trust boundaries prevents accidental secret leaks or unintended remote command execution.

---

## 1. Service & Default Binding Trust Matrix

| Service | Default Bind (`family-basic`) | Developer Profile | Intended Audience | Credential Tier | Risk Profile |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`Open WebUI`** | `0.0.0.0` | `0.0.0.0` | Household browser & mobile users | Invite-only accounts (`WEBUI_AUTH=True`, `BYPASS_MODEL_ACCESS_CONTROL=False`) | Application-level isolation; delegates authenticated Open WebUI UUIDs via `identity_proxy` |
| **`Brain Gateway`** | `0.0.0.0` | `0.0.0.0` | Household & dev OpenAI clients (`opencode-local`) | **Scoped User Tokens** (`role: "user"`, `pb-...`) | Server-side scoped to one canonical user; ignores user-supplied delegation headers |
| **`oMLX` + `Splash`** | **`127.0.0.1`** | `127.0.0.1` *(LAN opt-in)* | Local Open WebUI, Gateway, Brain | Admin / Master (`~/.omlx/api_key`) | Inference compute / memory eviction DoS; no shell execution |
| **`Personal-Brain`** | **`127.0.0.1`** | `127.0.0.1` *(LAN opt-in)* | Internal services + scoped MCP | 3 roles: `user`, `identity_proxy`, `admin` | Fail-closed auth; enforces server-side `Principal` isolation |
| **`m5-local-harness`** | **Disabled** | **`127.0.0.1` ONLY** | **Admin Developer ONLY** | **Separate Admin credential** | **HIGH: agent `run_shell` executes arbitrary commands under the host OS user** |

*(No default ports are hardcoded. `setup_server.sh` stores allocated ports and explicit bind addresses in `~/.config/m5-local/config.json`. Note: non-default ports reduce accidental port collisions, NOT targeted LAN port scanning — always rely on loopback bindings, fail-closed auth, and TLS.)*

> [!WARNING]
> **`m5-local-harness` Is Admin-Only and Disabled in `family-basic`:**
> A `git worktree` keeps repository edits reversible and isolated from uncommitted working changes, **but it is NOT an OS security sandbox**.
> - Agent tool `WorkspaceTools._run_shell()` executes commands with the full privileges of the macOS account running `com.local.harness-mcp` (readable SSH keys, local files, databases).
> - `_parse_verify_cmd()` provides **restricted verifier command parsing** (`shlex.split`, bare executable allowlist `{pytest, python, python3, ruff, uv}`, blocks `-c` inline Python unless `HARNESS_ALLOW_UNSAFE_VERIFY=1`), **not** execution sandboxing.
> - `com.local.harness-mcp.plist.template` binds `127.0.0.1` by default (`--profile developer`). Do not expose it on LAN without running it under an isolated VM (e.g., OrbStack) mounting only the target repo.

---

## 2. Authentication, Three Credential Roles & Identity Isolation

### Fail-Closed Defaults
- **`personal_brain.gateway`**, **`personal_brain.server`**, and **`harness_lab.mcp_server`** all **fail closed** (`HTTP 503 authentication_not_configured`) if started without configured credentials, and require explicit port/URL configuration.
- Credential/alias JSON caches (`_JsonFileCache`) reload under a thread lock and fail closed (clearing cached tokens) if a JSON file becomes malformed or unreadable, preventing revoked credentials from remaining valid.
- Unauthenticated `/health` endpoints return minimal `{"status": "ok", ...}` metadata without leaking active usernames or memory counts.

### Three Distinct Credential Roles (`~/.personal-brain/gateway_keys.json`)
Never reuse the oMLX/Admin master key for household clients or Open WebUI proxy calls:

1. **`role: "user"`** (`pb-<name>-...` scoped tokens):
   - Bound strictly server-side to one `user_id` -> `Principal(principal_id, canonical_user_id, role="user")`.
   - Ignores `X-User-ID`, `X-OpenWebUI-User-ID`, and payload `user` fields completely on Brain Gateway.
   - Cross-user `user_id` arguments (including `"default"` when not bound to `"default"`) and global `sync_flywheel` consolidation reject with `PermissionError` / `HTTP 403`.
   - Used for `opencode-local` (`Brain Gateway`) and `personal-brain` MCP (`m5-local-setup.sh --brain-token`).
2. **`role: "identity_proxy"`** (automatically provisioned at `~/.omlx/owui_proxy_key` for `Open WebUI`):
   - Permitted **only** for server-side proxies delegating an authenticated Open WebUI user ID (`X-OpenWebUI-User-ID` / payload `user_id`).
   - Rejects requests without a delegated user ID, and cannot invoke `/api/v1/consolidate` or `/api/v1/stats`.
3. **`role: "admin"`** (`~/.omlx/api_key` or explicit admin token):
   - Full administrative access and global consolidation/stats. Held **only** by the Mac mini administrator.

### Alias Graph Validation
`BrainStore` (`validate_aliases`) validates `user_aliases.json` on load and modification, rejecting empty targets, invalid characters, self-aliases, cycles (`a -> b -> a`), and alias chains deeper than `2` hops.

### DNS Rebinding Protection
Both MCP HTTP servers enable `TransportSecuritySettings(enable_dns_rebinding_protection=True)` using `MCP_ALLOWED_HOSTS` (defaulting to `127.0.0.1:*,localhost:*,*.local:*,*.ts.net:*`).

---

## 3. LAN HTTP vs. Encrypted Transport (TLS / Tailscale)

- Plain HTTP over LAN Wi-Fi (`http://<YOUR_MAC_HOST>.local:<PORT>`) is unencrypted on the local wireless segment. On untrusted or guest Wi-Fi, passive sniffers can observe Bearer tokens or chat text.
- For **encrypted TLS**, remote access away from home, or **iOS App / Safari mic & live camera (`getUserMedia`)**, use **Tailscale**:
  ```bash
  tailscale serve --bg "$M5_OPENWEBUI_PORT"
  ```
  This terminates TLS at Tailscale (`https://<YOUR_MAC_HOST>.<tailnet>.ts.net`) and forwards locally to `http://127.0.0.1:$M5_OPENWEBUI_PORT`. Do **not** expose any ports directly via router port-forwarding.

---

## 4. Outbound Network & Telemetry Disclosure

Core local model inference (`oMLX`), memory storage (`Personal-Brain`), gateway proxying (`Brain Gateway`), and local Open WebUI chat (`WEBUI_AUTH=True`, `BYPASS_MODEL_ACCESS_CONTROL=False`, `ENABLE_COMMUNITY_SHARING=False`, `SCARF_NO_ANALYTICS=True`, `DO_NOT_TRACK=true`) **do not phone home**.

Optional integrations make outbound requests only when enabled/invoked:

| Component | Destination | When Traffic Leaves Your LAN | How to Keep 100% Offline |
| :--- | :--- | :--- | :--- |
| **Open WebUI Web Search** | DuckDuckGo | Only when Web Search is triggered on a prompt | Set `ENABLE_WEB_SEARCH=False` in `com.local.open-webui.plist` or toggle off in UI |
| **Market Data Tool** (`market_data_tool.py`) | Yahoo Finance (`yfinance`), St. Louis Fed (`fred.stlouisfed.org`) | Only when a user calls market/FRED tools (60s TTL snapshot cache) | Disable the tool in Open WebUI Workspace -> Tools |
| **Antigravity (`agy`) / Copilot CLI** | Google Gemini / GitHub Copilot cloud | External cloud orchestrator runs prompts online even when calling local MCP tools | Use **`claude-local`** / **`opencode-local`** for zero-egress coding; set `COPILOT_OFFLINE=true` in Copilot CLI where supported |
| **Claude Code (`claude-local`)** | None (`oMLX` only) | Sets `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` | Already offline-ready |
| **OpenCode (`opencode-local`)** | None (`Brain Gateway` only) | Connects strictly to `m5-local` provider | Already offline-ready |
