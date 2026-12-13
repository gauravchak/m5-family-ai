# Agent Setup Prompt (Antigravity `agy` or Claude Code)

Copy and paste this prompt into **Antigravity** or **Claude Code** after cloning `m5-family-ai` onto your Apple Silicon Mac mini (server) or client laptop:

---

```text
Please inspect this m5-family-ai repository (README.md, SECURITY.md, docs/CONFIGURATION.md, deploy/, personal_brain/, harness_lab/) and help me set up my privacy-safe home AI stack cleanly, step by step.

Target role for THIS machine: [SERVER Mac mini / CLIENT Laptop]
Profile (if SERVER): [family-basic (recommended default) / developer]
Server mDNS hostname (e.g. from `scutil --get LocalHostName`): <YOUR_MAC_HOST>.local

Please follow these strict separation and safety rules:
1. Keep all personal data, API keys, SQLite databases, and user tokens strictly outside git (`~/.omlx/`, `~/.personal-brain/`, `~/open-webui/data/`, `~/.config/m5-local/`, `~/Library/LaunchAgents/`).
2. Read `SECURITY.md` and `docs/CONFIGURATION.md` first:
   - Under `family-basic` (default), omit `harness-mcp` completely, bind `oMLX` and `Personal-Brain` to `127.0.0.1`, expose only authenticated `Open WebUI` and `Brain Gateway` on LAN, keep `BYPASS_MODEL_ACCESS_CONTROL=False`, and use Open WebUI's dedicated `identity_proxy` credential (`~/.omlx/owui_proxy_key`).
   - Only enable `m5-local-harness` under `--profile developer`, keeping it bound to `127.0.0.1` (disclosing clearly that agent `run_shell` runs under the host macOS user unless isolated in a VM).
3. Never hardcode service ports: use `./deploy/bin/choose_ports.sh` / `setup_server.sh --profile <PROFILE> --auto-ports` to allocate and persist ports into `~/.config/m5-local/config.json` (`0600`) and export `~/.config/m5-local/client-bundle.json`.
4. Create isolated Python environments (`uv venv`): modular `[brain]` or `[dev]` (`Python 3.13`) for `m5-family-ai`, and a separate `uv` venv (`Python 3.12`) for pinned `open-webui` + `yfinance` + `curl_cffi` (never install globally).
5. On the SERVER Mac mini:
   - Verify prerequisites (`git`, `uv`, `hf`, `omlx`, `splash`) and download models via `./deploy/bin/download_models.sh`.
   - Bootstrap keys, plists, and configs via `HARNESS_PYTHON=~/py313base/bin/python ./deploy/bin/setup_server.sh --profile <PROFILE> --auto-ports`, add scoped `role: "user"` (`pb-...`) tokens in `~/.personal-brain/gateway_keys.json`, and bootstrap enabled LaunchAgents via `launchctl bootstrap gui/$(id -u)`.
6. On any CLIENT laptop (or additional Mac mini user):
   - Keep default `claude` and `opencode` untouched for external/cloud usage.
   - Use `./deploy/bin/m5-local-setup.sh --bundle client-bundle.json` with strict least privilege:
     * Family/Brain users get ONLY `--brain-token` (never oMLX master or Harness tokens).
     * Developer admins explicitly opt in with `--omlx-token` (for `claude-local`) and `--harness-token` (for `m5-local-harness` MCP).
7. Verify the Acceptance Checklist before reporting completion:
   1. `python scripts/secret_audit.py` exits `0` (`SECRET_AUDIT_OK`).
   2. `pytest -v` passes completely.
   3. `python -m harness_lab.runner --dry-check` exits `0`.
   4. `lsof -nP -iTCP -sTCP:LISTEN` confirms `oMLX`, `Personal-Brain`, and (if enabled) `Harness MCP` listen ONLY on `127.0.0.1` unless explicitly opted into LAN.
   5. Enabled `/health` endpoints return HTTP `200`, and `Personal-Brain` `/health` contains zero user lists.
   6. Unauthenticated requests to `Brain Gateway` `/v1/models`, `Personal-Brain` `/mcp`, and (if enabled) `Harness MCP` `/mcp` reject fail-closed (`401`).
   7. Scoped `pb-alice` credential cannot read/write `bob` or `"default"`, cannot override `X-User-ID`, and cannot run global `sync_flywheel` / `/api/v1/stats`.
   8. `identity_proxy` credential cannot query without a delegated `user_id` and cannot hit `/api/v1/consolidate` or `/api/v1/stats`.
   9. `~/.omlx/api_key`, `~/.personal-brain/gateway_keys.json`, `~/.config/m5-local/config.json`, and `~/open-webui/data` have `0600`/`0700` permissions.
   10. `opencode-local run "Reply OK"` succeeds via `Brain Gateway` with isolated memory, and Open WebUI enforces `WEBUI_AUTH=True` and `BYPASS_MODEL_ACCESS_CONTROL=False`.
```
