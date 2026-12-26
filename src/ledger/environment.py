"""Capture the code commit and the runtime environment for a snapshot."""

from __future__ import annotations

import platform
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from ledger.models import Environment


def installed_packages() -> dict[str, str]:
    """Name -> version for every installed distribution, like ``pip freeze``.

    Reads package metadata directly instead of shelling out to pip, so it
    works under uv, conda and plain venvs, and takes milliseconds.
    """
    out: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            out[name.lower()] = dist.version
    return dict(sorted(out.items()))


def local_packages() -> list[str]:
    """Distributions installed from a folder, archive or repository, not from an index."""
    return sorted(
        dist.metadata["Name"].lower()
        for dist in metadata.distributions()
        if dist.metadata["Name"] and dist.read_text("direct_url.json")
    )


def _git(root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def git_state(root: Path) -> tuple[str | None, str | None, bool | None]:
    """(commit, branch, dirty) for the repo containing ``root``, or Nones."""
    commit = _git(root, "rev-parse", "HEAD")
    if not commit:
        return None, None, None
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    dirty = None if status is None else bool(status)
    return commit, branch, dirty


def cpu_description() -> str:
    desc = platform.processor() or platform.machine()
    return desc or "unknown"


def capture(root: Path) -> Environment:
    commit, branch, dirty = git_state(root)
    return Environment(
        python_version=platform.python_version(),
        packages=installed_packages(),
        os=platform.platform(),
        cpu=cpu_description(),
        hostname=socket.gethostname() or None,
        git_commit=commit,
        git_branch=branch,
        git_dirty=dirty,
    )


def python_executable() -> str:
    return sys.executable
