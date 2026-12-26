"""Rebuild a snapshot's model from its recorded inputs and compare the two.

The rebuild sees only what the snapshot holds: its data, config and code are written to
an empty folder, its packages are installed at the recorded versions, and the container
has no network. A command that quietly depends on anything else fails here, which is the
point. The recorded model is never placed in that folder.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ledger import compare, environment
from ledger.compare import FileResult
from ledger.models import INPUT_AXES, Snapshot

if TYPE_CHECKING:
    from ledger.api import Ledger

FAILED = "failed"  # the command did not finish, so there is nothing to compare
VERIFIED = (compare.IDENTICAL, compare.EQUIVALENT)


class VerifyError(Exception):
    """The rebuild could not be attempted. The message says what to do next."""


@dataclass
class VerifyReport:
    snapshot: str
    verdict: str
    where: str  # the container image, or "this environment"
    rebuilds: int
    rtol: float | None
    files: list[FileResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    log: str = ""  # end of the command's output, when it failed
    duration_s: float = 0.0
    at: str = ""

    @property
    def verified(self) -> bool:
        return self.verdict in VERIFIED

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify(
    led: Ledger,
    ref: str,
    *,
    container: bool = True,
    image: str | None = None,
    requirements: Path | str | None = None,
    index_url: str | None = None,
    repeats: int = 1,
    rtol: float | None = None,
    ignore: Sequence[str] = (),
    network: bool = False,
    timeout: float | None = None,
    keep: bool = False,
) -> VerifyReport:
    snap = led.get(ref)
    if snap.run is None:
        raise VerifyError(
            f"snapshot {snap.short_id} has no recorded command, so there is nothing to run; "
            "record models with `ledger run ... -- COMMAND`"
        )
    if repeats < 1:
        raise VerifyError("repeats must be at least 1")
    started = time.perf_counter()
    notes: list[str] = []
    scratch = led.dir / "tmp"
    scratch.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="verify-", dir=scratch))
    try:
        if container:
            where = _image(snap, image, requirements, index_url, work, notes)
        else:
            where = "this environment"
            notes.extend(_environment_notes(snap))
        report = VerifyReport(snap.id, FAILED, where, repeats, rtol, notes=notes)
        folders = []
        for i in range(repeats):
            folder = work / f"rebuild-{i}"
            prepare(led, snap, folder)
            code, log = _execute(snap, folder, where if container else None, network, timeout)
            if code != 0:
                report.log = log[-4000:]
                notes.append(
                    f"the command exited with code {code}. If it could not find a file or "
                    "package, that input is missing from the snapshot"
                )
                break
            folders.append(folder)
        else:
            recorded = work / "recorded"
            led.checkout(snap.id, into=recorded, axes=["model"])
            report.files = _compare(led, snap, recorded, folders, rtol, ignore)
            report.verdict = compare.overall(report.files)
        report.duration_s = round(time.perf_counter() - started, 2)
        report.at = datetime.now(UTC).isoformat(timespec="seconds")
        led.db.add_verification(snap.id, report.at, report.verdict, report.to_dict())
        return report
    finally:
        if keep:
            notes.append(f"rebuilds kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


# ----- what the rebuild starts from ------------------------------------------


def prepare(led: Ledger, snap: Snapshot, folder: Path) -> None:
    """Fill ``folder`` with the recorded inputs, and make sure no recorded output is in it."""
    folder.mkdir()
    if "code" not in snap.axes:
        _extract_commit(led.root, snap, folder)
    model = snap.axes["model"]
    out = folder / model.root
    # A committed or shared output would make a command that writes nothing look right.
    if out.is_dir():
        shutil.rmtree(out)
    elif out.exists():
        out.unlink()
    inputs = [a for a in INPUT_AXES if a in snap.axes]
    if inputs:
        led.checkout(snap.id, into=folder, axes=inputs, force=True)
    (out if model.kind == "dir" else out.parent).mkdir(parents=True, exist_ok=True)


def _extract_commit(root: Path, snap: Snapshot, folder: Path) -> None:
    env = snap.environment
    if not env.git_commit:
        raise VerifyError(
            f"snapshot {snap.short_id} records neither code nor a git commit; "
            "pass --code to `ledger run` so the source is part of the snapshot"
        )
    if env.git_dirty:
        raise VerifyError(
            f"snapshot {snap.short_id} was made with uncommitted changes, so commit "
            f"{env.git_commit[:12]} is not the code that ran; pass --code to `ledger run`, "
            "or commit first"
        )
    proc = subprocess.run(
        ["git", "archive", "--format=tar", env.git_commit], cwd=root, capture_output=True
    )
    if proc.returncode:
        raise VerifyError(
            f"commit {env.git_commit[:12]} is not in this repository; fetch it first\n"
            + proc.stderr.decode(errors="replace").strip()
        )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as archive:
        archive.extractall(folder, filter="data")


def _environment_notes(snap: Snapshot) -> list[str]:
    now = environment.installed_packages()
    was = snap.environment.packages
    moved = sorted(n for n in was if now.get(n) != was[n])
    notes = []
    if moved:
        shown = ", ".join(f"{n} {was[n]} -> {now.get(n, 'missing')}" for n in moved[:5])
        more = f" and {len(moved) - 5} more" if len(moved) > 5 else ""
        notes.append(f"packages differ from the recorded ones: {shown}{more}")
    python = ".".join(map(str, sys.version_info[:3]))
    if python != snap.environment.python_version:
        notes.append(f"python is {python}, recorded {snap.environment.python_version}")
    return notes


# ----- running ---------------------------------------------------------------


def _docker(*args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args], capture_output=True, text=True, errors="replace", **kwargs
        )
    except FileNotFoundError:
        raise VerifyError(
            "docker is not installed; install it, or pass --here to rebuild with the "
            "packages of this environment"
        ) from None


def _image(
    snap: Snapshot,
    image: str | None,
    requirements: Path | str | None,
    index_url: str | None,
    work: Path,
    notes: list[str],
) -> str:
    """Build (or reuse) an image with the recorded Python and packages."""
    if image and not requirements:
        notes.append(f"{image} was used as it is; its packages were not checked")
        return image
    assert snap.run is not None
    if requirements:
        wanted = Path(requirements).read_text(encoding="utf-8")
    else:
        local = set(snap.run.local_packages)
        packages = {
            n: v for n, v in snap.environment.packages.items() if n not in local and n != "pip"
        }
        wanted = "".join(f"{n}=={v}\n" for n, v in packages.items())
        if local:
            notes.append(f"not installed, because no index has them: {', '.join(sorted(local))}")
    base = image or f"python:{snap.environment.python_version}-slim"
    extra = f" --extra-index-url {index_url}" if index_url else ""
    dockerfile = (
        f"FROM {base}\nCOPY requirements.txt /requirements.txt\n"
        f"RUN pip install --no-cache-dir --no-deps{extra} -r /requirements.txt\n"
    )
    digest = hashlib.sha256((dockerfile + wanted).encode()).hexdigest()[:16]
    tag = f"ledger-verify:{digest}"
    if _docker("image", "inspect", tag).returncode == 0:
        return tag
    context = work / "image"
    context.mkdir()
    (context / "Dockerfile").write_text(dockerfile, newline="\n")
    (context / "requirements.txt").write_text(wanted, newline="\n")
    built = _docker("build", "-t", tag, str(context))
    if built.returncode:
        raise VerifyError(
            f"could not build an image with the recorded packages:\n{built.stderr[-2000:]}\n"
            "A package that only exists for another system can be left out with --requirements; "
            "an image that already works can be given with --image"
        )
    return tag


def _execute(
    snap: Snapshot, folder: Path, image: str | None, network: bool, timeout: float | None
) -> tuple[int, str]:
    assert snap.run is not None
    command, env = snap.run.command, snap.run.env
    if image is None:
        argv = [sys.executable, *command[1:]] if command[0] == "python" else command
        try:
            done = subprocess.run(
                argv,
                cwd=folder,
                env=os.environ | env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise VerifyError(f"the command did not finish within {timeout:g} seconds") from None
        except OSError as exc:
            raise VerifyError(f"could not start {command[0]!r}: {exc}") from None
        return done.returncode, done.stdout.decode(errors="replace")

    name = f"ledger-verify-{uuid.uuid4().hex[:12]}"
    args = ["run", "--rm", "--name", name, "-v", f"{folder}:/work", "-w", "/work"]
    args += ["-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    if not network:
        args += ["--network", "none"]
    if hasattr(os, "getuid"):  # so the rebuilt files belong to the caller
        args += ["--user", f"{os.getuid()}:{os.getgid()}"]
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    try:
        done = _docker(*args, image, *command, timeout=timeout)
    except subprocess.TimeoutExpired:
        _docker("rm", "-f", name)
        raise VerifyError(f"the command did not finish within {timeout:g} seconds") from None
    if done.returncode == 125:  # docker itself failed, not the command
        raise VerifyError(f"docker could not start the container:\n{done.stderr[-2000:]}")
    return done.returncode, done.stdout + done.stderr


def _compare(
    led: Ledger,
    snap: Snapshot,
    recorded: Path,
    folders: Sequence[Path],
    rtol: float | None,
    ignore: Sequence[str],
) -> list[FileResult]:
    def ignored(path: str) -> bool:
        return any(":" not in p and fnmatch(path, p) for p in ignore)

    paths = [e.path for e in led.entries(snap.id, "model") if not ignored(e.path)]
    results = [
        compare.compare_file(p, recorded / p, [f / p for f in folders], rtol, ignore) for p in paths
    ]
    model = snap.axes["model"]
    if model.kind == "dir":
        known = {e.path for e in led.entries(snap.id, "model")}
        extra = {
            p.relative_to(f).as_posix()
            for f in folders
            for p in (f / model.root).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        results += [
            FileResult(p, compare.DIFFERENT, "written by a rebuild but not in the snapshot")
            for p in sorted(extra - known)
            if not ignored(p)
        ]
    return results
