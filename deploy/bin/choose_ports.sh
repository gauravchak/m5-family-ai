#!/usr/bin/env bash
set -euo pipefail

# Allocate 5 distinct unused TCP ports in [7000, 17000] and write central config.json (or env exports).
# Usage:
#   ./deploy/bin/choose_ports.sh                         # Interactive: preview & optionally save ~/.config/m5-local/config.json
#   ./deploy/bin/choose_ports.sh --profile family-basic  # Configure family-basic (default) or developer profile
#   ./deploy/bin/choose_ports.sh --print                 # Print shell exports only
#   ./deploy/bin/choose_ports.sh --json                  # Print JSON config only
#   ./deploy/bin/choose_ports.sh --write [PATH]          # Write config.json (or .env if PATH ends with .env), chmod 600

MIN_PORT=7000
MAX_PORT=17000
PROFILE="family-basic"
MODE="interactive"
HOST_LOCAL="${LOCAL_HOSTNAME:-$(scutil --get LocalHostName 2>/dev/null || hostname -s || echo "localhost")}"
OUT_PATH="${HOME}/.config/m5-local/config.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --min) MIN_PORT="$2"; shift 2 ;;
    --max) MAX_PORT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --host) HOST_LOCAL="$2"; shift 2 ;;
    --print) MODE="print"; shift ;;
    --json) MODE="json"; shift ;;
    --write)
      MODE="write"
      if [[ $# -ge 2 && "${2:-}" != --* ]]; then
        OUT_PATH="$2"
        shift 2
      else
        shift
      fi
      ;;
    -h|--help)
      echo "Usage: $0 [--profile family-basic|developer] [--min 7000] [--max 17000] [--host HOST] [--print | --json | --write [PATH]]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

case "$PROFILE" in
  family-basic|developer) ;;
  *) echo "ERROR: --profile must be 'family-basic' or 'developer' (got: $PROFILE)" >&2; exit 1 ;;
esac

PY_BIN="$(command -v python3 || true)"
if [ -z "$PY_BIN" ]; then
  echo "ERROR: python3 is required to probe free TCP ports." >&2
  exit 1
fi

ALLOC_JSON="$("$PY_BIN" - "$MIN_PORT" "$MAX_PORT" "$PROFILE" "$HOST_LOCAL" <<'PYEOF'
import json
import secrets
import socket
import sys

lo = int(sys.argv[1])
hi = int(sys.argv[2])
profile = sys.argv[3]
host_local = sys.argv[4].strip() or "localhost"
if not host_local.endswith(".local") and host_local not in ("localhost", "127.0.0.1"):
    hostname = f"{host_local}.local"
else:
    hostname = host_local

if lo < 1024 or hi > 65535 or (hi - lo) < 20:
    raise SystemExit(f"Invalid port range [{lo}, {hi}]; choose a range inside 1024..65535 with >=20 ports.")

def is_port_free(port: int) -> bool:
    for addr in ("127.0.0.1", "0.0.0.0"):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.settimeout(0.15)
            if addr == "127.0.0.1" and s.connect_ex((addr, port)) == 0:
                return False
        finally:
            s.close()
        b = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            b.bind((addr, port))
        except OSError:
            return False
        finally:
            b.close()
    return True

chosen: list[int] = []
attempts = 0
while len(chosen) < 5 and attempts < 2000:
    attempts += 1
    cand = lo + secrets.randbelow(hi - lo + 1)
    if cand in chosen:
        continue
    if is_port_free(cand):
        chosen.append(cand)

if len(chosen) < 5:
    raise SystemExit(f"Could not find 5 free ports in [{lo}, {hi}] after {attempts} attempts.")

omlx, gw, owui, mcp, brain = chosen
cfg = {
    "schema_version": 1,
    "profile": profile,
    "server": {"hostname": hostname},
    "services": {
        "omlx": {"enabled": True, "bind": "127.0.0.1", "port": omlx},
        "brain": {"enabled": True, "bind": "127.0.0.1", "port": brain},
        "gateway": {"enabled": True, "bind": "0.0.0.0", "port": gw},
        "openwebui": {"enabled": True, "bind": "0.0.0.0", "port": owui},
        "harness": {"enabled": (profile == "developer"), "bind": "127.0.0.1", "port": mcp},
    },
}
print(json.dumps(cfg, indent=2))
PYEOF
)"

render_exports() {
  "$PY_BIN" - "$ALLOC_JSON" <<'PYEOF'
import json, sys
cfg = json.loads(sys.argv[1])
sv = cfg["services"]
lines = [
    f"export M5_OMLX_PORT={sv['omlx']['port']}",
    f"export M5_BRAIN_GW_PORT={sv['gateway']['port']}",
    f"export M5_OPENWEBUI_PORT={sv['openwebui']['port']}",
    f"export M5_HARNESS_MCP_PORT={sv['harness']['port']}",
    f"export M5_PERSONAL_BRAIN_PORT={sv['brain']['port']}",
    f'export OMLX_BASE_URL="http://127.0.0.1:{sv["omlx"]["port"]}/v1"',
    f'export PERSONAL_BRAIN_URL="http://127.0.0.1:{sv["brain"]["port"]}"',
]
print("\n".join(lines))
PYEOF
}

write_atomic() {
  local dest="$1"
  local content="$2"
  "$PY_BIN" - "$dest" "$content" <<'PYEOF'
import os, pathlib, sys, tempfile
dest = pathlib.Path(sys.argv[1])
content = sys.argv[2]
dest.parent.mkdir(parents=True, exist_ok=True)
fd, tmp = tempfile.mkstemp(dir=str(dest.parent), prefix=".tmp_", text=True)
try:
    os.write(fd, (content.rstrip("\n") + "\n").encode("utf-8"))
    os.fsync(fd)
    os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, dest)
except Exception:
    try:
        os.close(fd)
    except Exception:
        pass
    if os.path.exists(tmp):
        os.unlink(tmp)
    raise
PYEOF
}

if [ "$MODE" = "print" ]; then
  render_exports
  exit 0
fi

if [ "$MODE" = "json" ]; then
  printf '%s\n' "$ALLOC_JSON"
  exit 0
fi

if [ "$MODE" = "write" ]; then
  case "$OUT_PATH" in
    *.env)
      EXPORTS="$(render_exports)"
      write_atomic "$OUT_PATH" "$EXPORTS"
      echo "Saved env exports (chmod 600) to: $OUT_PATH"
      printf '%s\n' "$EXPORTS"
      ;;
    *)
      write_atomic "$OUT_PATH" "$ALLOC_JSON"
      echo "Saved server config (chmod 600) to: $OUT_PATH"
      ;;
  esac
  exit 0
fi

echo "==> Allocated free random ports in [${MIN_PORT}, ${MAX_PORT}] (profile=${PROFILE}):"
echo ""
render_exports
echo ""
read -r -p "Save configuration to ${OUT_PATH} (chmod 600)? [y/N] " REPLY
case "${REPLY:-N}" in
  y|Y|yes|YES)
    write_atomic "$OUT_PATH" "$ALLOC_JSON"
    echo "Saved ${OUT_PATH}. Run: ./deploy/bin/setup_server.sh --profile ${PROFILE}"
    ;;
  *)
    echo "Not saved to disk. Export the env lines above or run: ./deploy/bin/setup_server.sh --profile ${PROFILE} --auto-ports"
    ;;
esac
