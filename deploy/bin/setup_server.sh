#!/usr/bin/env bash
set -euo pipefail

# Bootstrap Mac mini LaunchAgents, local keys, oMLX configs, and client enrollment bundles.
# Safe & idempotent: keeps existing ~/.omlx/api_key, settings.json, and user tokens if present.
# Uses ~/.config/m5-local/config.json as canonical configuration (or M5_*_PORT env vars / --auto-ports).

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOME_DIR="${HOME}"
OPENWEBUI_DIR="${OPENWEBUI_DIR:-${HOME_DIR}/open-webui}"
HOST_LOCAL="${LOCAL_HOSTNAME:-$(scutil --get LocalHostName 2>/dev/null || hostname -s || echo "localhost")}"

PROFILE=""
CONFIG_PATH="${HOME_DIR}/.config/m5-local/config.json"
AUTO_PORTS=0
EXPOSE_LAN_OMLX=0
EXPOSE_LAN_BRAIN=0
EXPOSE_LAN_HARNESS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --auto-ports) AUTO_PORTS=1; shift ;;
    --expose-lan-omlx) EXPOSE_LAN_OMLX=1; shift ;;
    --expose-lan-brain) EXPOSE_LAN_BRAIN=1; shift ;;
    --expose-lan-harness) EXPOSE_LAN_HARNESS=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--profile family-basic|developer] [--config PATH] [--auto-ports] [--expose-lan-omlx] [--expose-lan-brain] [--expose-lan-harness]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

# Pick a Python 3.11+ interpreter that has installed packages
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
if [ -z "$PY_BIN" ] || ! PYTHONPATH="$REPO_DIR" "$PY_BIN" -c 'import sys, sqlite_vec, mcp, personal_brain; assert sys.version_info >= (3, 11)' 2>/dev/null; then
  echo "ERROR: Set HARNESS_PYTHON to a Python >=3.11 interpreter with m5-family-ai[brain] installed (e.g. ~/py313base/bin/python)." >&2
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

# Auto-allocate config.json once if requested and missing
if [ ! -f "$CONFIG_PATH" ] && [ "$AUTO_PORTS" -eq 1 ]; then
  "${REPO_DIR}/deploy/bin/choose_ports.sh" --profile "${PROFILE:-family-basic}" --host "$HOST_LOCAL" --write "$CONFIG_PATH"
fi

# Resolve effective ports, binds, and profile from config.json + optional explicit env vars
RESOLVED_LINE="$("$PY_BIN" - "$CONFIG_PATH" "$PROFILE" "$HOST_LOCAL" "$EXPOSE_LAN_OMLX" "$EXPOSE_LAN_BRAIN" "$EXPOSE_LAN_HARNESS" <<'PYEOF'
import json
import os
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1])
cli_profile = sys.argv[2].strip()
host_local = sys.argv[3].strip() or "localhost"
lan_omlx = int(sys.argv[4])
lan_brain = int(sys.argv[5])
lan_harness = int(sys.argv[6])

cfg = {}
if cfg_path.is_file():
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

profile = cli_profile or cfg.get("profile") or "family-basic"
if profile not in ("family-basic", "developer"):
    raise SystemExit(f"ERROR: Invalid profile {profile!r}; expected 'family-basic' or 'developer'.")

if profile == "developer":
    # Fail fast if harness_lab deps aren't present
    import harness_lab  # noqa: F401

sv = cfg.get("services") or {}

def resolve_port(svc: str, env_var: str, required: bool) -> int:
    raw = os.environ.get(env_var, "").strip()
    if raw:
        val = int(raw)
    elif svc in sv and sv[svc].get("port"):
        val = int(sv[svc]["port"])
    else:
        if required:
            raise SystemExit(
                f"ERROR: Missing configuration for '{svc}' ({env_var} / {cfg_path}).\n"
                f"Run ./deploy/bin/choose_ports.sh --profile {profile} --write (or pass --auto-ports) first."
            )
        return 0
    if not (1024 <= val <= 65535):
        raise SystemExit(f"ERROR: Port {val} for '{svc}' must be in 1024..65535.")
    return val

omlx_port = resolve_port("omlx", "M5_OMLX_PORT", True)
gw_port = resolve_port("gateway", "M5_BRAIN_GW_PORT", True)
owui_port = resolve_port("openwebui", "M5_OPENWEBUI_PORT", True)
brain_port = resolve_port("brain", "M5_PERSONAL_BRAIN_PORT", True)
harness_port = resolve_port("harness", "M5_HARNESS_MCP_PORT", profile == "developer")

used = [omlx_port, gw_port, owui_port, brain_port] + ([harness_port] if harness_port else [])
if len(set(used)) != len(used):
    raise SystemExit(f"ERROR: Configured ports must be mutually distinct (got {used}).")

def resolve_bind(svc: str, default_bind: str, force_lan: int) -> str:
    if force_lan:
        return "0.0.0.0"
    if svc in sv and sv[svc].get("bind"):
        return str(sv[svc]["bind"])
    return default_bind

omlx_bind = resolve_bind("omlx", "127.0.0.1", lan_omlx)
brain_bind = resolve_bind("brain", "127.0.0.1", lan_brain)
gw_bind = resolve_bind("gateway", "0.0.0.0", 0)
owui_bind = resolve_bind("openwebui", "0.0.0.0", 0)
harness_bind = resolve_bind("harness", "127.0.0.1", lan_harness)

if not host_local.endswith(".local") and host_local not in ("localhost", "127.0.0.1"):
    hostname = f"{host_local}.local"
else:
    hostname = host_local
if cfg.get("server", {}).get("hostname"):
    hostname = str(cfg["server"]["hostname"])

out_cfg = {
    "schema_version": 1,
    "profile": profile,
    "server": {"hostname": hostname},
    "services": {
        "omlx": {"enabled": True, "bind": omlx_bind, "port": omlx_port},
        "brain": {"enabled": True, "bind": brain_bind, "port": brain_port},
        "gateway": {"enabled": True, "bind": gw_bind, "port": gw_port},
        "openwebui": {"enabled": True, "bind": owui_bind, "port": owui_port},
        "harness": {"enabled": (profile == "developer"), "bind": harness_bind, "port": harness_port},
    },
}
print(json.dumps(out_cfg))
PYEOF
)"

# Persist canonical config.json atomically (0600) and emit sanitized client-bundle.json (0644)
"$PY_BIN" - "$CONFIG_PATH" "$HOME_DIR" "$RESOLVED_LINE" <<'PYEOF'
import json, os, pathlib, sys, tempfile
cfg_path = pathlib.Path(sys.argv[1])
home_dir = pathlib.Path(sys.argv[2])
cfg = json.loads(sys.argv[3])

def write_atomic(dest: pathlib.Path, content: str, mode: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), prefix=".tmp_", text=True)
    try:
        os.write(fd, (content.rstrip("\n") + "\n").encode("utf-8"))
        os.fsync(fd)
        os.close(fd)
        os.chmod(tmp, mode)
        os.replace(tmp, dest)
    except Exception:
        try:
            os.close(fd)
        except Exception:
            pass
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

write_atomic(cfg_path, json.dumps(cfg, indent=2), 0o600)

sv = cfg["services"]
bundle_services = {
    "gateway_port": sv["gateway"]["port"],
    "openwebui_port": sv["openwebui"]["port"],
}
if sv["brain"]["bind"] != "127.0.0.1":
    bundle_services["brain_mcp_port"] = sv["brain"]["port"]
if sv["omlx"]["bind"] != "127.0.0.1":
    bundle_services["omlx_port"] = sv["omlx"]["port"]
if sv["harness"]["enabled"] and sv["harness"]["bind"] != "127.0.0.1":
    bundle_services["harness_mcp_port"] = sv["harness"]["port"]

bundle = {
    "schema_version": 1,
    "profile": cfg["profile"],
    "hostname": cfg["server"]["hostname"],
    "services": bundle_services,
}
bundle_path = home_dir / ".config" / "m5-local" / "client-bundle.json"
write_atomic(bundle_path, json.dumps(bundle, indent=2), 0o644)
PYEOF

eval "$("$PY_BIN" - "$RESOLVED_LINE" <<'PYEOF'
import json, shlex, sys
cfg = json.loads(sys.argv[1])
sv = cfg["services"]
print(f"EFF_PROFILE={shlex.quote(cfg['profile'])}")
print(f"EFF_HOSTNAME={shlex.quote(cfg['server']['hostname'])}")
print(f"M5_OMLX_PORT={sv['omlx']['port']}")
print(f"M5_OMLX_BIND={shlex.quote(sv['omlx']['bind'])}")
print(f"M5_PERSONAL_BRAIN_PORT={sv['brain']['port']}")
print(f"M5_BRAIN_BIND={shlex.quote(sv['brain']['bind'])}")
print(f"M5_BRAIN_GW_PORT={sv['gateway']['port']}")
print(f"M5_GW_BIND={shlex.quote(sv['gateway']['bind'])}")
print(f"M5_OPENWEBUI_PORT={sv['openwebui']['port']}")
print(f"M5_OPENWEBUI_BIND={shlex.quote(sv['openwebui']['bind'])}")
print(f"M5_HARNESS_MCP_PORT={sv['harness']['port']}")
print(f"M5_HARNESS_BIND={shlex.quote(sv['harness']['bind'])}")
PYEOF
)"

echo "==> Setting up M5 Family AI (profile=${EFF_PROFILE}, config=${CONFIG_PATH})"
mkdir -p "${HOME_DIR}/.omlx/models" "${HOME_DIR}/.omlx/logs" "${HOME_DIR}/.cache/omlx-ssd"
mkdir -p "${HOME_DIR}/.personal-brain" "${HOME_DIR}/Library/LaunchAgents"
mkdir -p "${OPENWEBUI_DIR}/data" "${OPENWEBUI_DIR}/logs" "${REPO_DIR}/runs" "${REPO_DIR}/flywheel"
chmod 700 "${HOME_DIR}/.personal-brain" "${HOME_DIR}/.omlx" "${OPENWEBUI_DIR}/data" "${REPO_DIR}/runs" "${REPO_DIR}/flywheel"

if [ ! -f "${HOME_DIR}/.omlx/api_key" ]; then
  OMLX_KEY="omlx-$(openssl rand -hex 20)"
  printf '%s\n' "$OMLX_KEY" > "${HOME_DIR}/.omlx/api_key"
  chmod 600 "${HOME_DIR}/.omlx/api_key"
  echo "==> Generated new oMLX admin key at ~/.omlx/api_key"
else
  OMLX_KEY="$(tr -d '\r\n' < "${HOME_DIR}/.omlx/api_key")"
  chmod 600 "${HOME_DIR}/.omlx/api_key"
fi

# Dedicated scoped identity_proxy credential for Open WebUI filter (not the master admin key)
OWUI_PROXY_FILE="${HOME_DIR}/.omlx/owui_proxy_key"
if [ ! -f "$OWUI_PROXY_FILE" ]; then
  OWUI_PROXY_KEY="pb-owui-proxy-$(openssl rand -hex 20)"
  printf '%s\n' "$OWUI_PROXY_KEY" > "$OWUI_PROXY_FILE"
  chmod 600 "$OWUI_PROXY_FILE"
else
  OWUI_PROXY_KEY="$(tr -d '\r\n' < "$OWUI_PROXY_FILE")"
  chmod 600 "$OWUI_PROXY_FILE"
fi

# Atomically ensure gateway_keys.json exists and includes Open WebUI's identity_proxy role
"$PY_BIN" - "${HOME_DIR}/.personal-brain/gateway_keys.json" "$OWUI_PROXY_KEY" <<'PYEOF'
import json, os, pathlib, sys, tempfile
keys_path = pathlib.Path(sys.argv[1])
proxy_key = sys.argv[2]
data = {}
if keys_path.is_file():
    data = json.loads(keys_path.read_text(encoding="utf-8"))
if proxy_key not in data:
    data[proxy_key] = {"role": "identity_proxy", "user_name": "OpenWebUI Service Proxy"}
    fd, tmp = tempfile.mkstemp(dir=str(keys_path.parent), prefix=".tmp_", text=True)
    try:
        os.write(fd, (json.dumps(data, indent=2) + "\n").encode("utf-8"))
        os.fsync(fd)
        os.close(fd)
        os.chmod(tmp, 0o600)
        os.replace(tmp, keys_path)
    except Exception:
        try:
            os.close(fd)
        except Exception:
            pass
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
else:
    os.chmod(keys_path, 0o600)
PYEOF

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
  "$PY_BIN" - "$REPO_DIR/deploy/configs/omlx_settings.example.json" "${HOME_DIR}/.omlx/settings.json" "$HOME_DIR" "$HOST_LOCAL" "$OMLX_KEY" "$OMLX_SECRET" "$SPLASH_BIN" "$M5_OMLX_PORT" "$M5_OMLX_BIND" <<'PYEOF'
import json, pathlib, sys
src, dst, home, host, key, sec, splash, omlx_port, omlx_bind = sys.argv[1:]
txt = pathlib.Path(src).read_text()
txt = txt.replace("/Users/<YOUR_USER>", home)
txt = txt.replace("<YOUR_MAC_HOST>", host)
txt = txt.replace("<REPLACE_WITH_OMLX_API_KEY>", key)
txt = txt.replace("<REPLACE_WITH_OMLX_SECRET_KEY>", sec)
data = json.loads(txt)
data.setdefault("server", {})["host"] = omlx_bind
data["server"]["port"] = int(omlx_port)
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
  "$PY_BIN" - "$tmpl" "$out" "$HOME_DIR" "$PY_BIN" "$REPO_DIR" "$OPENWEBUI_DIR" "$OMLX_KEY" "$OWUI_PROXY_KEY" "$WEBUI_SECRET" "$OMLX_BIN" "$M5_OMLX_PORT" "$M5_OMLX_BIND" "$M5_BRAIN_GW_PORT" "$M5_GW_BIND" "$M5_OPENWEBUI_PORT" "$M5_OPENWEBUI_BIND" "$M5_HARNESS_MCP_PORT" "$M5_HARNESS_BIND" "$M5_PERSONAL_BRAIN_PORT" "$M5_BRAIN_BIND" <<'PYEOF'
import pathlib, sys
(
    tmpl, out, home, py, repo, owui, key, owui_brain_key, secret, omlx_bin,
    omlx_port, omlx_bind, gw_port, gw_bind, owui_port, owui_bind,
    mcp_port, mcp_bind, brain_port, brain_bind,
) = sys.argv[1:]
txt = pathlib.Path(tmpl).read_text()
for k, v in {
    "__HOME__": home,
    "__PYTHON__": py,
    "__REPO_DIR__": repo,
    "__OPENWEBUI_DIR__": owui,
    "__OMLX_KEY__": key,
    "__OWUI_BRAIN_KEY__": owui_brain_key,
    "__WEBUI_SECRET__": secret,
    "__OMLX_BIN__": omlx_bin,
    "__M5_OMLX_PORT__": omlx_port,
    "__M5_OMLX_BIND__": omlx_bind,
    "__M5_BRAIN_GW_PORT__": gw_port,
    "__M5_GW_BIND__": gw_bind,
    "__M5_OPENWEBUI_PORT__": owui_port,
    "__M5_OPENWEBUI_BIND__": owui_bind,
    "__M5_HARNESS_MCP_PORT__": mcp_port,
    "__M5_HARNESS_BIND__": mcp_bind,
    "__M5_PERSONAL_BRAIN_PORT__": brain_port,
    "__M5_BRAIN_BIND__": brain_bind,
}.items():
    txt = txt.replace(k, v)
pathlib.Path(out).write_text(txt)
PYEOF
}

SERVICES_TO_START=(omlx personal-brain brain-gateway open-webui)
if [ "$EFF_PROFILE" = "developer" ]; then
  SERVICES_TO_START+=(harness-mcp)
fi

for name in "${SERVICES_TO_START[@]}"; do
  plist="${HOME_DIR}/Library/LaunchAgents/com.local.${name}.plist"
  render_plist "${REPO_DIR}/deploy/plists/com.local.${name}.plist.template" "$plist"
  chmod 600 "$plist"
  plutil -lint "$plist" >/dev/null
done
echo "==> Rendered and validated LaunchAgent plists (${SERVICES_TO_START[*]})"

if [ "$EFF_PROFILE" = "family-basic" ] && [ -f "${HOME_DIR}/Library/LaunchAgents/com.local.harness-mcp.plist" ]; then
  echo "NOTE: com.local.harness-mcp.plist exists from a previous run. Bootout/remove it if staying on family-basic." >&2
fi

if [ -d /opt/homebrew/bin ] && [ -w /opt/homebrew/bin ]; then
  cp "${REPO_DIR}/deploy/bin/claude-local" /opt/homebrew/bin/claude-local
  cp "${REPO_DIR}/deploy/bin/opencode-local" /opt/homebrew/bin/opencode-local
  chmod 755 /opt/homebrew/bin/claude-local /opt/homebrew/bin/opencode-local
  echo "==> Installed claude-local and opencode-local into /opt/homebrew/bin"
fi

cat <<EOF

Configured profile: ${EFF_PROFILE}
  - Config JSON (server source of truth): ${CONFIG_PATH}
  - Sanitized client bundle: ~/.config/m5-local/client-bundle.json
  - Bindings:
      oMLX=${M5_OMLX_BIND}:${M5_OMLX_PORT}
      Personal-Brain=${M5_BRAIN_BIND}:${M5_PERSONAL_BRAIN_PORT}
      Brain-Gateway=${M5_GW_BIND}:${M5_BRAIN_GW_PORT}
      Open-WebUI=${M5_OPENWEBUI_BIND}:${M5_OPENWEBUI_PORT}
EOF
if [ "$EFF_PROFILE" = "developer" ]; then
  echo "      Harness-MCP=${M5_HARNESS_BIND}:${M5_HARNESS_MCP_PORT} (Admin-Only)"
fi

cat <<EOF

Next steps:
  1. Download models via ./deploy/bin/download_models.sh (see README.md).
  2. Disable sleep on the Mac mini:
       sudo pmset -a sleep 0 standby 0 hibernatemode 0 disksleep 0 displaysleep 10 autorestart 1 womp 1 tcpkeepalive 1
  3. Add per-user scoped tokens to ~/.personal-brain/gateway_keys.json BEFORE starting daemons.
  4. Bootstrap active services (inside a logged-in GUI session):
       uid=\$(id -u)
       for s in ${SERVICES_TO_START[*]}; do
         launchctl bootout "gui/\$uid" ~/Library/LaunchAgents/com.local.\${s}.plist 2>/dev/null || true
         launchctl bootstrap "gui/\$uid" ~/Library/LaunchAgents/com.local.\${s}.plist
       done
  5. Verify listening bindings:
       lsof -nP -iTCP -sTCP:LISTEN
EOF
