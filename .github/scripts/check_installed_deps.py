"""Check that the installed dependencies match _wnetdeconv_metadata.BASE_DEPENDENCIES.

reinstall.sh builds with --no-deps (to keep editable checkouts of pylmcf and wnet),
so pip never checks that the installed versions satisfy the declared requirements.
This script does:

  * a git pin (NAME @ git+URL@SHA) is satisfied by a non-editable install built
    from exactly SHA (pip records it in direct_url.json), or by an editable
    checkout whose HEAD contains SHA (a checkout ahead of the pin is allowed);
  * a version requirement (NAME>=X) is satisfied by an installed version in range.

Usage: python .github/scripts/check_installed_deps.py [--fix]

Exit status 0 if everything matches, 1 otherwise. With --fix, non-editable
installs that do not match are reinstalled from the declared requirement with
pip install --no-deps; editable checkouts are never touched.
"""
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlparse

from packaging.requirements import Requirement

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# No .pyc for _wnetdeconv_metadata: a cached copy is reused when an edit keeps the
# file's size and modification second (e.g. replacing one SHA by another).
sys.dont_write_bytecode = True
from _wnetdeconv_metadata import BASE_DEPENDENCIES  # noqa: E402


def git(path, *args):
    return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True)


def check(req):
    """Return (ok, editable, message) for one requirement."""
    try:
        dist = metadata.distribution(req.name)
    except metadata.PackageNotFoundError:
        return False, False, "not installed"
    version = dist.version
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    editable = bool(direct.get("dir_info", {}).get("editable"))

    if not req.url:
        if req.specifier.contains(version, prereleases=True):
            return True, editable, f"{version} satisfies '{req.specifier or 'any'}'"
        return False, editable, f"{version} does not satisfy '{req.specifier}'"

    pin = req.url.rsplit("@", 1)[-1]
    if editable:
        path = unquote(urlparse(direct.get("url", "")).path)
        head = git(path, "rev-parse", "HEAD")
        if head.returncode != 0:
            return False, True, f"editable install at {path}, which is not a git checkout"
        head = head.stdout.strip()
        if head == pin:
            return True, True, f"editable checkout {path} at the pinned commit"
        if git(path, "merge-base", "--is-ancestor", pin, head).returncode == 0:
            return True, True, f"editable checkout {path} at {head[:12]}, ahead of the pin {pin[:12]}"
        return False, True, (f"editable checkout {path} at {head[:12]} does not contain the "
                             f"pinned commit {pin[:12]} (git -C {path} fetch, then check it out or merge it)")

    commit = direct.get("vcs_info", {}).get("commit_id")
    if commit == pin:
        return True, False, f"{version} built from the pinned commit"
    source = f"commit {commit[:12]}" if commit else "a package index (no git commit recorded)"
    return False, False, f"{version} installed from {source}, pin is {pin[:12]}"


def main():
    fix = "--fix" in sys.argv[1:]
    failed = []
    for spec in BASE_DEPENDENCIES:
        req = Requirement(spec)
        ok, editable, message = check(req)
        print(f"  {'ok  ' if ok else 'FAIL'} {req.name}: {message}")
        if not ok:
            failed.append((spec, editable))
    if not failed:
        return 0
    fixable = [spec for spec, editable in failed if not editable]
    if fix and fixable:
        print("Reinstalling: " + ", ".join(fixable))
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                        "--force-reinstall", *fixable], check=True)
        return main_without_fix()
    print("\nInstalled dependencies do not match _wnetdeconv_metadata.BASE_DEPENDENCIES.")
    for spec in fixable:
        print(f'  fix: pip install --no-deps --force-reinstall "{spec}"')
    if fixable:
        print("  or rerun with --fix (reinstall.sh --fix-deps).")
    return 1


def main_without_fix():
    sys.argv = sys.argv[:1]
    print("After reinstall:")
    return main()


if __name__ == "__main__":
    sys.exit(main())
