#!/bin/bash
#
#   ./reinstall.sh                  editable install; refuses to build if the installed
#                                   pylmcf / wnet do not match BASE_DEPENDENCIES
#   ./reinstall.sh --fix-deps       first reinstall mismatched (non-editable) dependencies
#                                   from the declared requirements
#   ./reinstall.sh --skip-dep-check build against whatever is installed

DEP_CHECK=check
for arg in "$@"; do
    case "$arg" in
        --fix-deps) DEP_CHECK=fix ;;
        --skip-dep-check) DEP_CHECK=skip ;;
        *) echo "usage: ./reinstall.sh [--fix-deps | --skip-dep-check]" >&2; exit 2 ;;
    esac
done
cd "$(dirname "$0")" || exit 1

# Persistent CMake build dir, keyed on host + active venv. Each venv has its
# own Python ABI and its own nanobind install, so a single shared dir would be
# reconfigured (forcing a full nanobind rebuild) every time you switch venvs.
TAG="$(hostname -s)_$(python -c 'import sys, os; print(os.path.basename(sys.prefix))')"

# --no-build-isolation lets CMake reuse the venv's nanobind at a stable path
# (the whole point of the persistent dir), but needs the build deps already
# present in the active venv. nanobind_backend is in the list because a split-mode
# extension built without it in the venv links fine and then fails at import.
# Fall back to an isolated build otherwise. --no-deps with it: when pylmcf or
# wnet is pinned to a git revision, resolving dependencies would replace the
# venv's (editable) checkouts with builds of those revisions.
if python -c 'import scikit_build_core, nanobind, pylmcf, wnet, nanobind_backend' 2>/dev/null; then
    ISOLATION="--no-build-isolation --no-deps"
    # --no-deps means pip never checks the installed dependencies against the
    # requirements; check them here, before anything is uninstalled.
    if [ "$DEP_CHECK" != skip ]; then
        echo "reinstall.sh: checking installed dependencies against _wnetdeconv_metadata.py" >&2
        FIX_ARG=
        [ "$DEP_CHECK" = fix ] && FIX_ARG=--fix
        if ! python .github/scripts/check_installed_deps.py $FIX_ARG >&2; then
            echo "reinstall.sh: not building (use --fix-deps, or --skip-dep-check to build anyway)" >&2
            exit 1
        fi
    fi
else
    echo "reinstall.sh: build deps missing in this venv -> isolated build (nanobind will recompile)" >&2
    ISOLATION=
fi

pip uninstall -y wnetdeconv

SKBUILD_BUILD_DIR="_skbuild_${TAG}" VERBOSE=1 pip install -v -e . $ISOLATION
