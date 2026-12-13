#!/usr/bin/env bash
set -euo pipefail

# Configure local/client CLI profiles (`opencode-local`, `claude-local`, MCP configs)
# with strict least-privilege credential separation:
#   - `--brain-token`   -> Brain Gateway (`opencode-local`) and scoped `personal-brain` MCP (only if Brain MCP port configured)
#   - `--omlx-token`    -> `claude-local` (oMLX inference ONLY; never copied into MCP configs)
#   - `--harness-token` -> opt-in Admin-Only `m5-local-harness` MCP

HOST=""
BRAIN_TOKEN=""
OMLX_TOKEN=""
HARNESS_TOKEN=""
OMLX_PORT="${M5_OMLX_PORT:-}"
GATEWAY_PORT="${M5_BRAIN_GW_PORT:-}"
HARNESS_PORT="${M5_HARNESS_MCP_PORT:-}"
BRAIN_PORT="${M5_PERSONAL_BRAIN_PORT:-}"
BUNDLE_PATH=""

if [ -f "${HOME}/.config/m5-local/ports.env" ]; then
  # shellcheck disable=SC1090
  source "${HOME}/.config/m5-local/ports.env"
  OMLX_PORT="${OMLX_PORT:-${M5_OMLX_PORT:-}}"
  GATEWAY_PORT="${GATEWAY_PORT:-${M5_BRAIN_GW_PORT:-}}"
  HARNESS_PORT="${HARNESS_PORT:-${M5_HARNESS_MCP_PORT:-}}"
  BRAIN_PORT="${BRAIN_PORT:-${M5_PERSONAL_BRAIN_PORT:-}}"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle) BUNDLE_PATH="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --brain-token) BRAIN_TOKEN="$2"; shift 2 ;;
    --omlx-token) OMLX_TOKEN="$2"; shift 2 ;;
    --harness-token) HARNESS_TOKEN="$2"; shift 2 ;;
    --omlx-port) OMLX_PORT="$2"; shift 2 ;;
    --gateway-port) GATEWAY_PORT="$2"; shift 2 ;;
    --harness-port) HARNESS_PORT="$2"; shift 2 ;;
    --brain-port) BRAIN_PORT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --brain-token <pb-user-token> [--bundle PATH | --gateway-port PORT] [--brain-port PORT] [--omlx-token TOKEN --omlx-port PORT] [--harness-token TOKEN --harness-port PORT] [--host HOST]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

# Auto-read client-bundle.json (or local config.json) if no explicit bundle path was passed
if [ -z "$BUNDLE_PATH" ]; then
  if [ -f "${HOME}/.config/m5-local/client-bundle.json" ]; then
    BUNDLE_PATH="${HOME}/.config/m5-local/client-bundle.json"
  elif [ -f "${HOME}/.config/m5-local/config.json" ]; then
    BUNDLE_PATH="${HOME}/.config/m5-local/config.json"
  fi
fi

if [ -n "$BUNDLE_PATH" ] && [ -f "$BUNDLE_PATH" ]; then
  eval "$(/usr/bin/python3 - "$BUNDLE_PATH" <<'PYEOF'
import json, pathlib, shlex, sys
b = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
sv = b.get("services") or {}
host = (b.get("hostname") or b.get("server", {}).get("hostname") or "").strip()
if host:
    print(f"BUNDLE_HOST={shlex.quote(host)}")
if "gateway_port" in sv:
    print(f"BUNDLE_GW={int(sv['gateway_port'])}")
elif isinstance(sv.get("gateway"), dict) and sv["gateway"].get("port"):
    print(f"BUNDLE_GW={int(sv['gateway']['port'])}")
if "brain_mcp_port" in sv:
    print(f"BUNDLE_BRAIN={int(sv['brain_mcp_port'])}")
elif isinstance(sv.get("brain"), dict) and sv["brain"].get("port"):
    print(f"BUNDLE_BRAIN={int(sv['brain']['port'])}")
if "omlx_port" in sv:
    print(f"BUNDLE_OMLX={int(sv['omlx_port'])}")
elif isinstance(sv.get("omlx"), dict) and sv["omlx"].get("port"):
    print(f"BUNDLE_OMLX={int(sv['omlx']['port'])}")
if "harness_mcp_port" in sv:
    print(f"BUNDLE_HARNESS={int(sv['harness_mcp_port'])}")
elif isinstance(sv.get("harness"), dict) and sv["harness"].get("enabled") and sv["harness"].get("port"):
    print(f"BUNDLE_HARNESS={int(sv['harness']['port'])}")
PYEOF
)"
  HOST="${HOST:-${BUNDLE_HOST:-}}"
  GATEWAY_PORT="${GATEWAY_PORT:-${BUNDLE_GW:-}}"
  BRAIN_PORT="${BRAIN_PORT:-${BUNDLE_BRAIN:-}}"
  OMLX_PORT="${OMLX_PORT:-${BUNDLE_OMLX:-}}"
  HARNESS_PORT="${HARNESS_PORT:-${BUNDLE_HARNESS:-}}"
fi

HOST="${HOST:-127.0.0.1}"

if [ -z "$BRAIN_TOKEN" ]; then
  read -rsp "Enter your Brain Gateway token (pb-...): " BRAIN_TOKEN
  echo ""
fi

if [ -z "$GATEWAY_PORT" ]; then
  echo "ERROR: Missing Brain Gateway port. Pass --gateway-port <PORT>, --bundle <client-bundle.json>, or set M5_BRAIN_GW_PORT." >&2
  exit 1
fi

if [ -n "$OMLX_TOKEN" ] && [ -z "$OMLX_PORT" ]; then
  echo "ERROR: --omlx-token requires --omlx-port (or M5_OMLX_PORT)." >&2
  exit 1
fi

if [ -n "$HARNESS_TOKEN" ] && [ -z "$HARNESS_PORT" ]; then
  echo "ERROR: --harness-token requires --harness-port (or M5_HARNESS_MCP_PORT)." >&2
  exit 1
fi

mkdir -p "${HOME}/.config/m5-local" "${HOME}/.config/opencode"
chmod 700 "${HOME}/.config/m5-local"

{
  if [ -n "$OMLX_PORT" ] && [ -n "$OMLX_TOKEN" ]; then
    printf 'export M5_OMLX_PORT="%s"\n' "$OMLX_PORT"
    printf 'export M5_OMLX_URL="http://%s:%s"\n' "$HOST" "$OMLX_PORT"
    printf 'export M5_OMLX_TOKEN="%s"\n' "$OMLX_TOKEN"
  fi
  printf 'export M5_BRAIN_GW_PORT="%s"\n' "$GATEWAY_PORT"
  printf 'export M5_BRAIN_GW_URL="http://%s:%s/v1"\n' "$HOST" "$GATEWAY_PORT"
  printf 'export M5_BRAIN_TOKEN="%s"\n' "$BRAIN_TOKEN"
  if [ -n "$BRAIN_PORT" ]; then
    printf 'export M5_PERSONAL_BRAIN_PORT="%s"\n' "$BRAIN_PORT"
  fi
  if [ -n "$HARNESS_PORT" ] && [ -n "$HARNESS_TOKEN" ]; then
    printf 'export M5_HARNESS_MCP_PORT="%s"\n' "$HARNESS_PORT"
    printf 'export M5_HARNESS_TOKEN="%s"\n' "$HARNESS_TOKEN"
  fi
  printf 'export M5_CLAUDE_MODEL="qwen4-35b-a3b-oq4e"\n'
} > "${HOME}/.config/m5-local/env"
chmod 600 "${HOME}/.config/m5-local/env"

/usr/bin/python3 - "$HOST" "$BRAIN_TOKEN" "$HARNESS_TOKEN" "$GATEWAY_PORT" "$HARNESS_PORT" "$BRAIN_PORT" <<'PYEOF'
import json, os, pathlib, sys
host, brain_tok, harness_tok, gw_port, harness_port, brain_port = sys.argv[1:7]
cfg_dir = pathlib.Path.home() / ".config" / "m5-local"

mcp_servers = {}
opencode_mcp = {}

if brain_port:
    mcp_servers["personal-brain"] = {
        "type": "http",
        "url": f"http://{host}:{brain_port}/mcp",
        "headers": {"Authorization": f"Bearer {brain_tok}"},
    }
    opencode_mcp["personal-brain"] = {
        "type": "remote",
        "url": f"http://{host}:{brain_port}/mcp",
        "oauth": False,
        "headers": {"Authorization": "Bearer {env:M5_BRAIN_TOKEN}"},
    }

if harness_tok and harness_port:
    mcp_servers["m5-local-harness"] = {
        "type": "http",
        "url": f"http://{host}:{harness_port}/mcp",
        "headers": {"Authorization": f"Bearer {harness_tok}"},
    }
    opencode_mcp["m5-local-harness"] = {
        "type": "remote",
        "url": f"http://{host}:{harness_port}/mcp",
        "oauth": False,
        "headers": {"Authorization": "Bearer {env:M5_HARNESS_TOKEN}"},
    }

mcp_path = cfg_dir / "mcp.json"
if mcp_servers:
    mcp_path.write_text(json.dumps({"mcpServers": mcp_servers}, indent=2) + "\n")
    os.chmod(mcp_path, 0o600)
elif mcp_path.exists():
    mcp_path.unlink()

cfg = {
    "$schema": "https://opencode.ai/config.json",
    "providers": {
        "m5-local": {
            "name": f"M5 Pro Local ({host}:{gw_port} Brain Gateway)",
            "package": "@opencode/ai/providers/openai-compatible",
            "env": ["M5_BRAIN_TOKEN"],
            "settings": {
                "baseURL": f"http://{host}:{gw_port}/v1",
                "timeout": 300000,
            },
            "models": {
                "qwen4-35b-a3b-oq4e": {
                    "name": "Qwen4-35B-A3B-oQ4e (M5 Pro Default)",
                    "capabilities": {"tools": True, "temperature": True},
                    "limit": {"context": 65536, "output": 8192},
                },
                "qwen3.6-35b-a3b-4bit": {
                    "name": "Qwen3.6-35B-A3B-4bit (Fast Backup)",
                    "capabilities": {"tools": True, "temperature": True},
                    "limit": {"context": 65536, "output": 8192},
                },
                "qwen3.8-27b-oq4e": {
                    "name": "Qwen3.8-27B-oQ4e (Dense Verifier)",
                    "capabilities": {"tools": True, "temperature": True},
                    "limit": {"context": 65536, "output": 8192},
                },
            },
        }
    },
    "model": "m5-local/qwen4-35b-a3b-oq4e",
}
if opencode_mcp:
    cfg["mcp"] = {"servers": opencode_mcp}

oc_path = cfg_dir / "opencode.json"
oc_path.write_text(json.dumps(cfg, indent=2) + "\n")
os.chmod(oc_path, 0o600)
print(f"Wrote {oc_path}")
PYEOF

echo "Configured local profile at ~/.config/m5-local/"
