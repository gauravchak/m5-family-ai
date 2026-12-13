#!/usr/bin/env bash
set -euo pipefail

HOST="127.0.0.1"
BRAIN_TOKEN=""
OMLX_TOKEN=""
OMLX_PORT="${M5_OMLX_PORT:-}"
GATEWAY_PORT="${M5_BRAIN_GW_PORT:-}"
HARNESS_PORT="${M5_HARNESS_MCP_PORT:-}"
BRAIN_PORT="${M5_PERSONAL_BRAIN_PORT:-}"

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
    --host) HOST="$2"; shift 2 ;;
    --brain-token) BRAIN_TOKEN="$2"; shift 2 ;;
    --omlx-token) OMLX_TOKEN="$2"; shift 2 ;;
    --omlx-port) OMLX_PORT="$2"; shift 2 ;;
    --gateway-port) GATEWAY_PORT="$2"; shift 2 ;;
    --harness-port) HARNESS_PORT="$2"; shift 2 ;;
    --brain-port) BRAIN_PORT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --brain-token <pb-user-token> --gateway-port <PORT> [--omlx-token <omlx-token> --omlx-port <PORT> --harness-port <PORT> --brain-port <PORT>] [--host 127.0.0.1|<YOUR_MAC_HOST>.local]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [ -z "$BRAIN_TOKEN" ]; then
  read -rsp "Enter your Brain Gateway token (pb-...): " BRAIN_TOKEN
  echo ""
fi

if [ -z "$GATEWAY_PORT" ]; then
  echo "ERROR: Missing Brain Gateway port. Pass --gateway-port <PORT> or set M5_BRAIN_GW_PORT (or run ./deploy/bin/choose_ports.sh)." >&2
  exit 1
fi

if [ -n "$OMLX_TOKEN" ] && { [ -z "$OMLX_PORT" ] || [ -z "$HARNESS_PORT" ] || [ -z "$BRAIN_PORT" ]; }; then
  echo "ERROR: --omlx-token requires --omlx-port, --harness-port, and --brain-port (or M5_OMLX_PORT / M5_HARNESS_MCP_PORT / M5_PERSONAL_BRAIN_PORT in env)." >&2
  exit 1
fi

mkdir -p "${HOME}/.config/m5-local" "${HOME}/.config/opencode"
chmod 700 "${HOME}/.config/m5-local"

{
  if [ -n "$OMLX_PORT" ]; then
    printf 'export M5_OMLX_PORT="%s"\n' "$OMLX_PORT"
    printf 'export M5_OMLX_URL="http://%s:%s"\n' "$HOST" "$OMLX_PORT"
  fi
  printf 'export M5_BRAIN_GW_PORT="%s"\n' "$GATEWAY_PORT"
  printf 'export M5_BRAIN_GW_URL="http://%s:%s/v1"\n' "$HOST" "$GATEWAY_PORT"
  if [ -n "$HARNESS_PORT" ]; then
    printf 'export M5_HARNESS_MCP_PORT="%s"\n' "$HARNESS_PORT"
  fi
  if [ -n "$BRAIN_PORT" ]; then
    printf 'export M5_PERSONAL_BRAIN_PORT="%s"\n' "$BRAIN_PORT"
  fi
  printf 'export M5_BRAIN_TOKEN="%s"\n' "$BRAIN_TOKEN"
  printf 'export M5_OMLX_TOKEN="%s"\n' "$OMLX_TOKEN"
  printf 'export M5_MCP_TOKEN="%s"\n' "$OMLX_TOKEN"
  printf 'export M5_CLAUDE_MODEL="qwen4-35b-a3b-oq4e"\n'
} > "${HOME}/.config/m5-local/env"
chmod 600 "${HOME}/.config/m5-local/env"

if [ -n "$OMLX_TOKEN" ]; then
  cat > "${HOME}/.config/m5-local/mcp.json" <<EOF
{
  "mcpServers": {
    "m5-local-harness": {
      "type": "http",
      "url": "http://${HOST}:${HARNESS_PORT}/mcp",
      "headers": {
        "Authorization": "Bearer ${OMLX_TOKEN}"
      }
    },
    "personal-brain": {
      "type": "http",
      "url": "http://${HOST}:${BRAIN_PORT}/mcp",
      "headers": {
        "Authorization": "Bearer ${OMLX_TOKEN}"
      }
    }
  }
}
EOF
  chmod 600 "${HOME}/.config/m5-local/mcp.json"
else
  rm -f "${HOME}/.config/m5-local/mcp.json"
fi

/usr/bin/python3 - "$HOST" "$OMLX_TOKEN" "$GATEWAY_PORT" "$HARNESS_PORT" "$BRAIN_PORT" <<'PYEOF'
import json, os, pathlib, sys
host, omlx_tok, gw_port, harness_port, brain_port = sys.argv[1:6]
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
if omlx_tok:
    cfg["mcp"] = {
        "servers": {
            "m5-local-harness": {
                "type": "remote",
                "url": f"http://{host}:{harness_port}/mcp",
                "oauth": False,
                "headers": {"Authorization": "Bearer {env:M5_MCP_TOKEN}"},
            },
            "personal-brain": {
                "type": "remote",
                "url": f"http://{host}:{brain_port}/mcp",
                "oauth": False,
                "headers": {"Authorization": "Bearer {env:M5_MCP_TOKEN}"},
            },
        }
    }
p = pathlib.Path.home() / ".config" / "m5-local" / "opencode.json"
p.write_text(json.dumps(cfg, indent=2) + "\n")
os.chmod(p, 0o600)
print(f"Wrote {p}")
PYEOF
echo 'Setup complete! Test with: opencode-local run "Reply with OK"'
