#!/usr/bin/env bash
# Run low-altitude-logistics test cases.
#
#   ./run.sh list                                 # what cities and cases exist
#   ./run.sh assess bergen phoenix                # closed form only, instant
#   ./run.sh fly bergen --backend sumo            # headless `sumo`
#   ./run.sh fly bergen --gui                     # watch it in `sumo-gui`
#   ./run.sh congestion phoenix                   # traffic sweep -> v_T
#   ./run.sh suite                                # all analytical experiments
#
#   ./run.sh fly bergen                           ./run.sh fly --city bergen                # alias
#   ./run.sh fly bergen,phoenix                   ./run.sh fly all
# Finds the project's virtualenv and SUMO automatically; everything after the
# case name is passed straight through to experiments/run_case.py.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# --- interpreter ------------------------------------------------------------
if   [[ -x "$HERE/.venv/bin/python"  ]]; then PY="$HERE/.venv/bin/python"
elif [[ -x "$HERE/venv/bin/python"   ]]; then PY="$HERE/venv/bin/python"
elif command -v python3 >/dev/null 2>&1;  then PY="$(command -v python3)"
else
  echo "run.sh: no Python found. Create the environment first:" >&2
  echo "  python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# --- SUMO -------------------------------------------------------------------
# airfreight discovers SUMO on its own, but exporting SUMO_HOME here means
# the SUMO helper tools we shell out to (osmGet.py, randomTrips.py) see it too.
if [[ -z "${SUMO_HOME:-}" ]]; then
  if SUMO_DISCOVERED="$("$PY" -c \
      'import sys; sys.path.insert(0,"."); from airfreight.sumonet import sumo_home; print(sumo_home())' \
      2>/dev/null)"; then
    export SUMO_HOME="$SUMO_DISCOVERED"
  fi
fi

case "${1:-}" in
  ""|-h|--help|help)
    sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    echo
    exec "$PY" experiments/run_case.py list
    ;;
  doctor)
    echo "python    : $PY"
    "$PY" --version
    echo "SUMO_HOME : ${SUMO_HOME:-<not found>}"
    for b in sumo sumo-gui netconvert; do
      p="$(command -v "$b" || true)"
      [[ -z "$p" && -n "${SUMO_HOME:-}" ]] && p="$(dirname "$(dirname "$SUMO_HOME")")/bin/$b"
      if [[ -x "$p" ]]; then echo "  $b: $p"; else echo "  $b: NOT FOUND"; fi
    done
    "$PY" - <<'EOF'
import importlib, sys
sys.path.insert(0, ".")
need = ["numpy", "matplotlib", "scipy", "networkx", "osmnx", "traci", "sumolib"]
for m in need:
    try:
        importlib.import_module(m)
        print(f"  {m}: ok")
    except Exception as e:
        print(f"  {m}: MISSING ({e.__class__.__name__})")
EOF
    ;;
  *)
    exec "$PY" experiments/run_case.py "$@"
    ;;
esac
