#!/usr/bin/env bash
set -euo pipefail

# Choose 5 distinct unused TCP ports in [7000, 17000] for M5 Family AI services.
# Usage:
#   ./deploy/bin/choose_ports.sh                 # Interactive: print exports & optionally write ~/.config/m5-local/ports.env
#   ./deploy/bin/choose_ports.sh --print         # Print `export ...` lines only (for eval or copy-paste)
#   ./deploy/bin/choose_ports.sh --write [PATH]  # Write chmod 600 env file non-interactively

MIN_PORT=7000
MAX_PORT=17000
MODE="interactive"
OUT_PATH="${HOME}/.config/m5-local/ports.env"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --min) MIN_PORT="$2"; shift 2 ;;
    --max) MAX_PORT="$2"; shift 2 ;;
    --print) MODE="print"; shift ;;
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
      echo "Usage: $0 [--min 7000] [--max 17000] [--print | --write [PATH]]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

PY_BIN="$(command -v python3 || true)"
if [ -z "$PY_BIN" ]; then
  echo "ERROR: python3 is required to probe free TCP ports." >&2
  exit 1
fi

EXPORTS="$("$PY_BIN" - "$MIN_PORT" "$MAX_PORT" <<'PYEOF'
import secrets
import socket
import sys

lo = int(sys.argv[1])
hi = int(sys.argv[2])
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
lines = [
    f"export M5_OMLX_PORT={omlx}",
    f"export M5_BRAIN_GW_PORT={gw}",
    f"export M5_OPENWEBUI_PORT={owui}",
    f"export M5_HARNESS_MCP_PORT={mcp}",
    f"export M5_PERSONAL_BRAIN_PORT={brain}",
    f'export OMLX_BASE_URL="http://127.0.0.1:{omlx}/v1"',
    f'export PERSONAL_BRAIN_URL="http://127.0.0.1:{brain}"',
]
print("\n".join(lines))
PYEOF
)"

if [ "$MODE" = "print" ]; then
  printf '%s\n' "$EXPORTS"
  exit 0
fi

write_ports_file() {
  local dest="$1"
  mkdir -p "$(dirname "$dest")"
  printf '%s\n' "$EXPORTS" > "$dest"
  chmod 600 "$dest"
  echo "Saved port configuration (chmod 600) to: $dest"
}

if [ "$MODE" = "write" ]; then
  write_ports_file "$OUT_PATH"
  printf '%s\n' "$EXPORTS"
  echo ""
  echo "Activate these in your current shell before running setup_server.sh:"
  echo "  source \"$OUT_PATH\""
  exit 0
fi

echo "==> Selected 5 free random ports in [${MIN_PORT}, ${MAX_PORT}]:"
echo ""
printf '%s\n' "$EXPORTS"
echo ""
read -r -p "Save these exports to ${OUT_PATH} (chmod 600)? [y/N] " REPLY
case "${REPLY:-N}" in
  y|Y|yes|YES)
    write_ports_file "$OUT_PATH"
    echo ""
    echo "Run this before ./deploy/bin/setup_server.sh:"
    echo "  source \"${OUT_PATH}\""
    ;;
  *)
    echo "Not saved to disk. Export the lines above in your shell before running ./deploy/bin/setup_server.sh."
    ;;
esac
