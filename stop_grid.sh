#!/bin/sh
# Graceful stop for the grid scripts built on grid_search.run_grid
# (run_grid.py, run_grid_gt.py, run_grid_gt_1D.py, run_grid_with_noise.py,
# run_mixture_2D_gaussian_filter.py, run_magnetstein.py, ...).
#
#   sh stop_grid.sh           request a stop: running grids start no new grid
#                             points, finish the running ones, write their CSV
#                             and exit with status 75; grid scripts started
#                             afterwards (the rest of a run_*.sh loop) exit at
#                             once without computing anything.
#   sh stop_grid.sh -clear    withdraw the request; also needed before the next
#                             run if the stop file is left over.
#   sh stop_grid.sh -status   show whether a stop is requested and which grid
#                             processes are running.
#
# The stop file is STOP_GRID in the directory the grids were started from (this
# repository's root, where the run_*.sh scripts are run), or $GRID_STOP_FILE if
# set; set the same GRID_STOP_FILE here and for the run to stop only that run.
# Every grid started from that directory honours it.
#
# Runs started before grid_search.py supported the stop file need
# stop_pool_after_current.sh instead.

cd "$(dirname "$0")" || exit 1
STOP_FILE=${GRID_STOP_FILE:-STOP_GRID}

list_grids () {
    ps -axo pid,etime,command | grep -E "python[^ ]* [^ ]*(run_grid|run_magnetstein|run_mixture_2D|mixture_2D_with_noise)[^ ]*\.py" | grep -v grep
}

case "$1" in
    "")
        date "+stop requested at %Y-%m-%d %H:%M:%S" > "$STOP_FILE"
        echo "Created $(pwd)/$STOP_FILE."
        echo "Running grids finish their current grid points and exit; later grids in a loop do not start."
        echo "Remove the file before the next run: sh stop_grid.sh -clear"
        ;;
    -clear)
        if [ -e "$STOP_FILE" ]; then
            rm -f "$STOP_FILE" && echo "Removed $(pwd)/$STOP_FILE."
        else
            echo "No stop file ($(pwd)/$STOP_FILE)."
        fi
        ;;
    -status)
        if [ -e "$STOP_FILE" ]; then
            echo "Stop requested: $(pwd)/$STOP_FILE ($(cat "$STOP_FILE"))"
        else
            echo "No stop requested."
        fi
        echo "Running grid processes:"
        list_grids || echo "  none"
        ;;
    *)
        echo "usage: sh stop_grid.sh [-clear | -status]" >&2
        exit 2
        ;;
esac
