#!/usr/bin/env bash
set -euo pipefail

# Bootstrap the Mac mini LaunchAgents, local keys, oMLX configs, and shared CLI wrappers.
# Safe & idempotent: keeps existing ~/.omlx/api_key, settings.json, and secrets if present.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOME_DIR="${HOME}"
OPENWEBUI_DIR="${OPENWEBUI_DIR:-${HOME_DIR}/open-webui}"
HOST_LOCAL="${LOCAL_HOSTNAME:-$(scutil --get LocalHostName 2>/dev/null || hostname -s)}"

# Require explicit port configuration (no hardcoded defaults).
missing_ports=()
for var in M5_OMLX_PORT M5_BRAIN_GW_PORT M5_OPENWEBUI_PORT M5_HARNESS_MCP_PORT M5_PERSONAL_BRAIN_PORT; do
  if [ -z "${!var:-}" ]; then
    missing_ports+=("$var")
  fi
done
if [ ${#missing_ports[@]} -gt 0 ]; then
  echo "ERROR: Missing required port environment variable(s): ${missing_ports[*]}" >&2
  echo "Run ./deploy/bin/choose_ports.sh first to pick 5 free random ports (7000..17000), export (or source ~/.config/m5-local/ports.env) them, and re-run setup_server.sh." >&2
  exit 1
fi

python3 - "$M5_OMLX_PORT" "$M5_BRAIN_GW_PORT" "$M5_OPENWEBUI_PORT" "$M5_HARNESS_MCP_PORT" "$M5_PERSONAL_BRAIN_PORT" <<'PYEOF'
import sys
vals = [sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]]
names = ["M5_OMLX_PORT", "M5_BRAIN_GW_PORT", "M5_OPENWEBUI_PORT", "M5_HARNESS_MCP_PORT", "M5_PERSONAL_BRAIN_PORT"]
ports = []
for n, v in zip(names, vals):
    try:
        p = int(v)
    except ValueError:
        raise SystemExit(f"ERROR: {n}={v!r} is not a valid integer port.")
    if not (1024 <= p <= 65535):
        raise SystemExit(f"ERROR: {n}={p} must be in 1024..65535.")
    ports.append(p)
if len(set(ports)) != len(ports):
    raise SystemExit("ERROR: All 5 configured ports must be mutually distinct.")
PYEOF

# Pick a Python 3.11+ interpreter that has personal_brain + harness_lab + mcp installed
PY_BIN="${HARNESS_PYTHON:-}"
if [ -z "$PY_BIN" ] && [ -x "${HOME_DIR}/py313base/bin/python" ]; then
  PY_BIN="${HOME_DIR}/py313base/bin/python"
fi
if [ -z "$PY_BIN" ] && [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PY_BIN="${REPO_DIR}/.venv/bin/python"
fi
if [ -z "$PY_BIN" ]; then
  PY_BIN="$(command -v python3 || true)"
fi
if [ -z "$PY_BIN" ] || ! PYTHONPATH="$REPO_DIR" "$PY_BIN" -c 'import sys, mcp, sqlite_vec, personal_brain, harness_lab; assert sys.version_info >= (3, 11)' 2>/dev/null; then
  echo "ERROR: Set HARNESS_PYTHON to a Python >=3.11 interpreter with m5-family-ai installed (e.g. ~/py313base/bin/python)." >&2
  exit 1
fi

OMLX_BIN="${OMLX_BIN:-$(command -v omlx || true)}"
if [ -z "$OMLX_BIN" ] && [ -x "/opt/homebrew/bin/omlx" ]; then
  OMLX_BIN="/opt/homebrew/bin/omlx"
fi
if [ -z "$OMLX_BIN" ]; then
  echo "ERROR: 'omlx' CLI not found on PATH or /opt/homebrew/bin/omlx. Install via 'brew install jundot/omlx/omlx'." >&2
  exit 1
fi

SPLASH_BIN="${SPLASH_BIN:-$(command -v splash || true)}"
if [ -z "$SPLASH_BIN" ] && [ -x "/opt/homebrew/bin/splash" ]; then
  SPLASH_BIN="/opt/homebrew/bin/splash"
fi
if [ -z "$SPLASH_BIN" ]; then
  echo "ERROR: 'splash' CLI not found on PATH or /opt/homebrew/bin/splash. Install via 'brew install incoai/tap/splash'." >&2
  exit 1
fi

if [ ! -x "${OPENWEBUI_DIR}/.venv/bin/open-webui" ]; then
  echo "ERROR: '${OPENWEBUI_DIR}/.venv/bin/open-webui' not found. Install Open WebUI in OPENWEBUI_DIR first." >&2
  exit 1
fi

echo "==> Setting up M5 Family AI from: $REPO_DIR"
echo "    python: $PY_BIN | omlx: $OMLX_BIN | splash: $SPLASH_BIN"
mkdir -p "${HOME_DIR}/.omlx/models" "${HOME_DIR}/.omlx/logs" "${HOME_DIR}/.cache/omlx-ssd"
mkdir -p "${HOME_DIR}/.personal-brain" "${HOME_DIR}/Library/LaunchAgents"
mkdir -p "${OPENWEBUI_DIR}/data" "${OPENWEBUI_DIR}/logs" "${REPO_DIR}/runs" "${REPO_DIR}/flywheel"
chmod 700 "${HOME_DIR}/.personal-brain" "${HOME_DIR}/.omlx" "${OPENWEBUI_DIR}/data" "${REPO_DIR}/runs" "${REPO_DIR}/flywheel"

if [ ! -f "${HOME_DIR}/.omlx/api_key" ]; then
  OMLX_KEY="omlx-$(openssl rand -hex 20)"
  printf '%s\n' "$OMLX_KEY" > "${HOME_DIR}/.omlx/api_key"
  chmod 600 "${HOME_DIR}/.omlx/api_key"
  echo "==> Generated new oMLX API key at ~/.omlx/api_key"
else
  OMLX_KEY="$(tr -d '\r\n' < "${HOME_DIR}/.omlx/api_key")"
  echo "==> Reusing existing ~/.omlx/api_key"
fi

OMLX_SECRET_FILE="${HOME_DIR}/.omlx/omlx_secret"
if [ ! -f "$OMLX_SECRET_FILE" ]; then
  openssl rand -hex 32 > "$OMLX_SECRET_FILE"
  chmod 600 "$OMLX_SECRET_FILE"
fi
OMLX_SECRET="$(tr -d '\r\n' < "$OMLX_SECRET_FILE")"

WEBUI_SECRET_FILE="${HOME_DIR}/.omlx/openwebui_secret"
if [ ! -f "$WEBUI_SECRET_FILE" ]; then
  openssl rand -hex 32 > "$WEBUI_SECRET_FILE"
  chmod 600 "$WEBUI_SECRET_FILE"
fi
WEBUI_SECRET="$(tr -d '\r\n' < "$WEBUI_SECRET_FILE")"

if [ ! -f "${HOME_DIR}/.omlx/settings.json" ]; then
  "$PY_BIN" - "$REPO_DIR/deploy/configs/omlx_settings.example.json" "${HOME_DIR}/.omlx/settings.json" "$HOME_DIR" "$HOST_LOCAL" "$OMLX_KEY" "$OMLX_SECRET" "$SPLASH_BIN" "$M5_OMLX_PORT" <<'PYEOF'
import json, pathlib, sys
src, dst, home, host, key, sec, splash, omlx_port = sys.argv[1:]
txt = pathlib.Path(src).read_text()
txt = txt.replace("/Users/<YOUR_USER>", home)
txt = txt.replace("<YOUR_MAC_HOST>", host)
txt = txt.replace("<REPLACE_WITH_OMLX_API_KEY>", key)
txt = txt.replace("<REPLACE_WITH_OMLX_SECRET_KEY>", sec)
data = json.loads(txt)
data.setdefault("server", {})["port"] = int(omlx_port)
data.setdefault("integrations", {})["splash_path"] = splash
pathlib.Path(dst).write_text(json.dumps(data, indent=2) + "\n")
PYEOF
  chmod 600 "${HOME_DIR}/.omlx/settings.json"
  echo "==> Created ~/.omlx/settings.json"
fi

if [ ! -f "${HOME_DIR}/.omlx/model_settings.json" ]; then
  cp "${REPO_DIR}/deploy/configs/omlx_model_settings.example.json" "${HOME_DIR}/.omlx/model_settings.json"
  chmod 600 "${HOME_DIR}/.omlx/model_settings.json"
  echo "==> Created ~/.omlx/model_settings.json"
fi

render_plist() {
  local tmpl="$1"
  local out="$2"
  "$PY_BIN" - "$tmpl" "$out" "$HOME_DIR" "$PY_BIN" "$REPO_DIR" "$OPENWEBUI_DIR" "$OMLX_KEY" "$WEBUI_SECRET" "$OMLX_BIN" "$M5_OMLX_PORT" "$M5_BRAIN_GW_PORT" "$M5_OPENWEBUI_PORT" "$M5_HARNESS_MCP_PORT" "$M5_PERSONAL_BRAIN_PORT" <<'PYEOF'
import pathlib, sys
(
    tmpl, out, home, py, repo, owui, key, secret, omlx_bin,
    omlx_port, gw_port, owui_port, mcp_port, brain_port,
) = sys.argv[1:]
txt = pathlib.Path(tmpl).read_text()
for k, v in {
    "__HOME__": home,
    "__PYTHON__": py,
    "__REPO_DIR__": repo,
    "__OPENWEBUI_DIR__": owui,
    "__OMLX_KEY__": key,
    "__WEBUI_SECRET__": secret,
    "__OMLX_BIN__": omlx_bin,
    "__M5_OMLX_PORT__": omlx_port,
    "__M5_BRAIN_GW_PORT__": gw_port,
    "__M5_OPENWEBUI_PORT__": owui_port,
    "__M5_HARNESS_MCP_PORT__": mcp_port,
    "__M5_PERSONAL_BRAIN_PORT__": brain_port,
}.items():
    txt = txt.replace(k, v)
pathlib.Path(out).write_text(txt)
PYEOF
}

for name in omlx personal-brain brain-gateway harness-mcp open-webui; do
  plist="${HOME_DIR}/Library/LaunchAgents/com.local.${name}.plist"
  render_plist "${REPO_DIR}/deploy/plists/com.local.${name}.plist.template" "$plist"
  chmod 600 "$plist"
  plutil -lint "$plist" >/dev/null
done
echo "==> Rendered and validated 5 LaunchAgent plists in ~/Library/LaunchAgents/"

if [ -d /opt/homebrew/bin ] && [ -w /opt/homebrew/bin ]; then
  cp "${REPO_DIR}/deploy/bin/claude-local" /opt/homebrew/bin/claude-local
  cp "${REPO_DIR}/deploy/bin/opencode-local" /opt/homebrew/bin/opencode-local
  chmod 755 /opt/homebrew/bin/claude-local /opt/homebrew/bin/opencode-local
  echo "==> Installed claude-local and opencode-local into /opt/homebrew/bin"
else
  echo "WARNING: /opt/homebrew/bin is not writable; copy deploy/bin/claude-local and opencode-local onto your PATH manually." >&2
fi

if [ -d /Users/Shared ] && [ -w /Users/Shared ]; then
  cp "${REPO_DIR}/deploy/bin/m5-local-setup.sh" /Users/Shared/m5-local-setup.sh
  chmod 755 /Users/Shared/m5-local-setup.sh
  echo "==> Installed /Users/Shared/m5-local-setup.sh"
else
  echo "WARNING: /Users/Shared is not writable; share deploy/bin/m5-local-setup.sh manually." >&2
fi

cat <<EOF

Next steps (configured ports: oMLX=${M5_OMLX_PORT}, Gateway=${M5_BRAIN_GW_PORT}, OpenWebUI=${M5_OPENWEBUI_PORT}, HarnessMCP=${M5_HARNESS_MCP_PORT}, Brain=${M5_PERSONAL_BRAIN_PORT}):
  1. Download models & verify Splash tokenizer cache via ./deploy/bin/download_models.sh (see README.md).
  2. Disable sleep on the Mac mini:
       sudo pmset -a sleep 0 standby 0 hibernatemode 0 disksleep 0 displaysleep 10 autorestart 1 womp 1 tcpkeepalive 1
  3. Configure scoped user tokens in ~/.personal-brain/gateway_keys.json and ~/.personal-brain/user_aliases.json BEFORE starting daemons.
  4. Bootstrap services (in an active GUI login session):
       uid=\$(id -u)
       for s in omlx personal-brain brain-gateway harness-mcp open-webui; do
         launchctl bootout "gui/\$uid" ~/Library/LaunchAgents/com.local.\${s}.plist 2>/dev/null || true
         launchctl bootstrap "gui/\$uid" ~/Library/LaunchAgents/com.local.\${s}.plist
       done
EOF
