# Agent Setup Prompt (Antigravity `agy` or Claude Code)

Copy and paste this prompt into **Antigravity** or **Claude Code** after cloning `m5-family-ai` onto your Apple Silicon Mac mini (server) or client laptop:

---

```text
Please inspect this m5-family-ai repository (README.md, docs/, deploy/, personal_brain/, harness_lab/) and help me set up my privacy-safe home AI & local coding stack cleanly, step by step.

Target role for THIS machine: [SERVER Mac mini / CLIENT Laptop]
Server mDNS hostname (e.g. from `scutil --get LocalHostName`): <YOUR_MAC_HOST>.local

Please follow these strict separation and safety rules:
1. Keep all personal data, API keys, SQLite databases, and user tokens strictly outside git (`~/.omlx/`, `~/.personal-brain/`, `~/open-webui/data/`, `~/.config/m5-local/`, `~/Library/LaunchAgents/`).
2. Read `SECURITY.md` and `docs/CONFIGURATION.md` first: decide whether this setup is **`Family Basic`** (`oMLX`, `Brain Gateway`, `Open WebUI`, `Personal-Brain`) or **`Family + Developer`** (also Admin-Only `m5-local-harness` bound to `127.0.0.1` or trusted dev LAN).
3. Never hardcode service ports: run `./deploy/bin/choose_ports.sh` to allocate 5 free random ports in `7000..17000` (`M5_OMLX_PORT`, `M5_BRAIN_GW_PORT`, `M5_OPENWEBUI_PORT`, `M5_HARNESS_MCP_PORT`, `M5_PERSONAL_BRAIN_PORT`), export / `source ~/.config/m5-local/ports.env`, and confirm all 5 env vars are set before running `setup_server.sh`.
4. Create an isolated Python virtualenv (`uv venv`) or dedicated workbench for `m5-family-ai` (`Python 3.13`) and a separate `uv` venv for `open-webui` (`Python 3.12`, pinned `open-webui` + `yfinance` + `curl_cffi`, never install globally).
5. On the SERVER Mac mini:
   - Verify prerequisites (`git`, `uv`, `hf`, `omlx`, `splash`) and download models via `./deploy/bin/download_models.sh` (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` with `trust_remote_code: true`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `mlx-community/gemma-4-26b-a4b-it-4bit`, `mlx-community/Qwen3-Embedding-4B-4bit-DWQ`).
   - Bootstrap configs, keys, plists, and CLI wrappers via `HARNESS_PYTHON=~/py313base/bin/python ./deploy/bin/setup_server.sh`, then start LaunchAgents via `launchctl bootstrap gui/$(id -u)` (note LaunchAgents require a logged-in macOS GUI session).
   - Create isolated scoped tokens (`pb-...`) in `~/.personal-brain/gateway_keys.json` for each household member; never share `~/.omlx/api_key` or `M5_HARNESS_MCP_PORT` with non-admin users.
6. On any CLIENT laptop (or additional Mac mini user):
   - Keep default `claude` and `opencode` untouched for external/cloud usage.
   - Run `m5-local-setup.sh` passing the chosen server ports (`--gateway-port`, `--omlx-port`, `--harness-port`, `--brain-port` or sourced `ports.env`) to configure `claude-local` (`ANTHROPIC_SMALL_FAST_MODEL` + `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`) and `opencode-local` (`Brain Gateway` with `65536` context in OpenCode v2 `providers` + `mcp.servers` schema).
   - Configure MCP servers (`Personal-Brain` with scoped token; Admin-Only `Harness MCP`) for Antigravity (`~/.gemini/config/mcp_config.json`) and/or GitHub Copilot CLI (`~/.copilot/mcp-config.json`, `~/.copilot/providers.json`).
7. Verify every item on the **13-Point Acceptance Checklist** below before reporting completion:
   1. `python scripts/secret_audit.py` exits `0` (`SECRET_AUDIT_OK`).
   2. `pytest -v` passes completely.
   3. `python -m harness_lab.runner --dry-check` exits `0` (all tasks fail cleanly pre-edit).
   4. All 5 configured ports (`/v1/models` on `$M5_OMLX_PORT` and `/health` on `$M5_BRAIN_GW_PORT`, `$M5_OPENWEBUI_PORT`, `$M5_HARNESS_MCP_PORT` if enabled, `$M5_PERSONAL_BRAIN_PORT`) return HTTP `200`, and `Personal-Brain` `/health` contains zero user lists.
   5. Unauthenticated requests to `Brain Gateway` `/v1/models`, `Harness MCP` `/mcp`, and `Personal-Brain` `/mcp` reject fail-closed (`401`).
   6. A scoped `pb-alice-...` token calling `/api/v1/recall` or `brain_recall` with `user_id="bob"` rejects cross-user access (`403` / `PermissionError`).
   7. `~/.omlx/api_key`, `~/.personal-brain/gateway_keys.json`, `~/.config/m5-local/ports.env`, and `~/open-webui/data` have restrictive `0600`/`0700` permissions.
   8. `launchctl print gui/$(id -u)/com.local.personal-brain` (and other active plists) show running services.
   9. Plain `claude auth status` / `opencode` remain untouched for cloud usage.
   10. `claude-local -p "Reply OK"` succeeds against `$M5_OMLX_PORT`.
   11. `opencode-local run "Reply OK"` succeeds against `$M5_BRAIN_GW_PORT/v1` and retains/recalls scoped context.
   12. Antigravity `/mcp` and/or Copilot `/mcp` confirm `brain_status` (and `local_stack_status` for Admin).
   13. Open WebUI `http://<YOUR_MAC_HOST>.local:$M5_OPENWEBUI_PORT` shows login gate (`WEBUI_AUTH=True`), responds on `qwen4-35b-a3b-oq4e`, and (if Tailscale is enabled) serves HTTPS via `tailscale serve --bg "$M5_OPENWEBUI_PORT"`.
```
