#!/bin/sh
# Fallback graceful stop for a ProcessPoolExecutor job that cannot be told to
# stop, e.g. a grid started before grid_search.py supported STOP_GRID (such a
# run submits every grid point up front, so its workers take the next queued
# point as soon as they finish one).
#
#   sh stop_pool_after_current.sh PARENT_PID [MODULE:FUNCTION] [INTERVAL]
#
# PARENT_PID        the python process that owns the pool (the run_grid*.py
#                   process, not a worker).
# MODULE:FUNCTION   the function the workers run (default grid_search:_solve).
# INTERVAL          seconds between idle checks (default 60).
#
# Steps:
# 1. Stops the shell script that started PARENT_PID (if its parent is sh, bash
#    or zsh running a script), so no further runs of the loop start.
# 2. With sudo (macOS allows attaching to a process only as root), runs a patch
#    in every worker through sys.remote_exec (Python >= 3.14): MODULE.FUNCTION is
#    replaced by a function that sleeps forever. The grid point a worker is on
#    finishes and is saved; the next one it picks up only sleeps.
# 3. Waits until every worker has used under 5% CPU in two consecutive checks,
#    then terminates PARENT_PID and its workers.
# Results the parent writes as points complete are kept; anything it would only
# write on a normal exit (e.g. a final sorted rewrite) is not written.

set -u
PARENT=${1:?usage: sh stop_pool_after_current.sh PARENT_PID [MODULE:FUNCTION] [INTERVAL]}
TARGET=${2:-grid_search:_solve}
INTERVAL=${3:-60}
MODULE=${TARGET%%:*}
FUNC=${TARGET#*:}

PY=$(ps -o command= -p "$PARENT" | awk '{print $1}')
[ -n "$PY" ] || { echo "No process $PARENT." >&2; exit 1; }
case "$PY" in /*) ;; *) PY=$(command -v "$PY") ;; esac
"$PY" -c "import sys; sys.exit(sys.version_info < (3, 14))" ||
    { echo "$PY is older than Python 3.14 (no sys.remote_exec)." >&2; exit 1; }

workers () { pgrep -P "$PARENT" -f spawn_main; }
N=$(workers | wc -l | tr -d ' ')
[ "$N" -gt 0 ] || { echo "Process $PARENT has no multiprocessing workers." >&2; exit 1; }

# 1. Outer shell loop.
PPID_OF=$(ps -o ppid= -p "$PARENT" | tr -d ' ')
case "$(ps -o command= -p "$PPID_OF" 2>/dev/null)" in
    sh\ *.sh*|bash\ *.sh*|zsh\ *.sh*|/bin/sh\ *.sh*|/bin/bash\ *.sh*|/bin/zsh\ *.sh*)
        echo "Stopping outer script $PPID_OF: $(ps -o command= -p "$PPID_OF")"
        kill -TERM "$PPID_OF" ;;
esac

# 2. Patch the workers.
TMP=$(mktemp -d "${TMPDIR:-/tmp}/stop_pool.XXXXXX")
chmod 777 "$TMP"
cat > "$TMP/patch.py" <<EOF
import os, sys, time
_mod = sys.modules.get("$MODULE")
def _hold(*args, **kwargs):
    while True:
        time.sleep(3600)
if _mod is not None and hasattr(_mod, "$FUNC"):
    setattr(_mod, "$FUNC", _hold)
    status = "ok"
else:
    status = "$TARGET not found"
with open(os.path.join("$TMP", f"patched_{os.getpid()}"), "w") as f:
    f.write(status + "\n")
EOF
chmod 644 "$TMP/patch.py"
echo "Patching $N workers of $PARENT (sudo needed for sys.remote_exec):"
for p in $(workers); do
    sudo "$PY" -I -c "import sys; sys.remote_exec($p, '$TMP/patch.py')" && echo "  $p scheduled"
done

# 3. Wait for every worker to go idle, then stop the pool.
idle=0
while :; do
    sleep "$INTERVAL"
    PIDS=$(workers | paste -sd, -)
    [ -n "$PIDS" ] || break
    busy=$(ps -o %cpu= -p "$PIDS" | awk '$1 > 5' | wc -l | tr -d ' ')
    ok=$(cat "$TMP"/patched_* 2>/dev/null | grep -c '^ok$')
    bad=$(cat "$TMP"/patched_* 2>/dev/null | grep -vc '^ok$')
    echo "$(date +%H:%M:%S) busy workers: $busy of $N, patched: $ok of $N"
    [ "$bad" -gt 0 ] && echo "  patch failed in $bad workers: $(cat "$TMP"/patched_* | grep -v '^ok$' | sort -u)"
    if [ "$busy" -eq 0 ]; then idle=$((idle + 1)); else idle=0; fi
    [ "$idle" -ge 2 ] && break
done
PIDS=$(workers)
kill -TERM "$PARENT" $PIDS 2>/dev/null
sleep 3
kill -KILL "$PARENT" $PIDS 2>/dev/null
echo "Stopped $PARENT and its workers."
