"""Command line entry point: ``ledger``."""

from __future__ import annotations

import contextlib
import json
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import click

from ledger import __version__
from ledger.api import Ledger, LedgerError
from ledger.configdiff import ConfigParseError, load_config
from ledger.drift import DriftError
from ledger.models import AXES, Snapshot
from ledger.remote import Remote, RemoteError
from ledger.schema import check as check_config
from ledger.verify import VerifyError


def _open(root: str | None) -> Ledger:
    try:
        return Ledger.find(root)
    except (LedgerError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from None


def _when(timestamp: str) -> str:
    """A stored UTC timestamp to the second."""
    return timestamp[:19] + "Z"


def _human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="ledger")
@click.option(
    "--root",
    "-C",
    type=click.Path(file_okay=False),
    default=None,
    help="Directory holding .ledger/ (default: search upward from cwd).",
)
@click.pass_context
def main(ctx: click.Context, root: str | None) -> None:
    """Version data, model, config, code and environment as one snapshot."""
    ctx.obj = root


@main.command()
@click.argument("directory", type=click.Path(file_okay=False), default=".")
def init(directory: str) -> None:
    """Create .ledger/ in DIRECTORY (default: current directory)."""
    led = Ledger.init(directory)
    click.echo(f"initialized empty ledger in {led.dir}")


@main.command()
@click.option("--data", type=click.Path(exists=True), help="Data file or directory.")
@click.option("--model", type=click.Path(exists=True), help="Model weights file or directory.")
@click.option("--config", type=click.Path(exists=True), help="Config file (YAML, JSON or TOML).")
@click.option("--code", type=click.Path(exists=True), help="Source file or directory.")
@click.option("--tag", "-t", multiple=True, help="Tag; repeatable. `ledger diff` accepts tags.")
@click.option("--message", "-m", default=None, help="Free-text note.")
@click.option("--rehash", is_flag=True, help="Read every file, even ones that look unchanged.")
@click.option("--json", "as_json", is_flag=True, help="Print the snapshot record as JSON.")
@click.pass_obj
def snapshot(
    root: str | None,
    data: str | None,
    model: str | None,
    config: str | None,
    code: str | None,
    tag: tuple[str, ...],
    message: str | None,
    rehash: bool,
    as_json: bool,
) -> None:
    """Record the current data, model and config together with code and environment."""
    led = _open(root)
    try:
        sid = led.snapshot(data, model, config, tags=tag, message=message, rehash=rehash, code=code)
    except LedgerError as exc:
        raise click.ClickException(str(exc)) from None
    snap = led.get(sid)
    if as_json:
        click.echo(json.dumps(snap.to_dict(), indent=2))
        return
    _print_recorded(snap)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--model", required=True, type=click.Path(), help="What the command writes.")
@click.option("--data", type=click.Path(exists=True), help="Data the command reads.")
@click.option("--config", type=click.Path(exists=True), help="Config the command reads.")
@click.option("--code", type=click.Path(exists=True), help="Source file or directory.")
@click.option("--env", multiple=True, help="Environment variable to record by name; repeatable.")
@click.option("--tag", "-t", multiple=True, help="Tag; repeatable.")
@click.option("--message", "-m", default=None, help="Free-text note.")
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
@click.pass_obj
def run(
    root: str | None,
    model: str,
    data: str | None,
    config: str | None,
    code: str | None,
    env: tuple[str, ...],
    tag: tuple[str, ...],
    message: str | None,
    command: tuple[str, ...],
) -> None:
    """Run COMMAND and record it with its inputs and output, ready for `ledger verify`.

    Example: ledger run --data data --config c.yaml --code train.py --model out -- python train.py
    """
    led = _open(root)
    try:
        sid = led.run(command, model, data, config, code, tag, message, env)
    except LedgerError as exc:
        raise click.ClickException(str(exc)) from None
    snap = led.get(sid)
    _print_recorded(snap)
    if snap.run and snap.run.changed_inputs:
        click.echo(
            f"  note    the command changed its own inputs: {', '.join(snap.run.changed_inputs)}. "
            "The snapshot holds them as they were before the run"
        )


@main.command()
@click.argument("ref", default="HEAD")
@click.option("--here", is_flag=True, help="Use this Python environment, not a container.")
@click.option("--image", help="Container image to use instead of python:<recorded version>-slim.")
@click.option(
    "--requirements",
    type=click.Path(exists=True, dir_okay=False),
    help="Install these packages instead of every recorded one.",
)
@click.option("--index-url", help="Extra package index, for example a PyTorch one.")
@click.option("--repeats", default=1, show_default=True, help="Rebuild N times to measure spread.")
@click.option("--rtol", type=float, help="Accept numbers within this relative distance.")
@click.option("--ignore", multiple=True, help="Skip PATH or PATH:NAME; wildcards allowed.")
@click.option("--network", is_flag=True, help="Let the container reach the network.")
@click.option("--timeout", type=float, help="Give up on a rebuild after this many seconds.")
@click.option("--keep", is_flag=True, help="Keep the rebuilt folders.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def verify(
    root: str | None,
    ref: str,
    here: bool,
    image: str | None,
    requirements: str | None,
    index_url: str | None,
    repeats: int,
    rtol: float | None,
    ignore: tuple[str, ...],
    network: bool,
    timeout: float | None,
    keep: bool,
    as_json: bool,
) -> None:
    """Rebuild REF's model from its recorded inputs and check it against the record.

    Exits 0 when the rebuild matches, 1 when it does not, 2 when it could not run and
    3 when reruns differ too much from each other to tell.
    """
    led = _open(root)
    try:
        report = led.verify(
            ref,
            container=not here,
            image=image,
            requirements=requirements,
            index_url=index_url,
            repeats=repeats,
            rtol=rtol,
            ignore=ignore,
            network=network,
            timeout=timeout,
            keep=keep,
        )
    except (LedgerError, LookupError, VerifyError) as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(2)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2))
    else:
        times = "once" if report.rebuilds == 1 else f"{report.rebuilds} times"
        click.echo(f"rebuilt {report.snapshot[:12]} {times} in {report.where}")
        for r in report.files:
            click.echo(f"  {r.outcome:<12} {r.path}" + (f"  ({r.detail})" if r.detail else ""))
        if report.log:
            click.echo("  | " + "\n  | ".join(report.log.strip().splitlines()[-15:]))
        for note in report.notes:
            click.echo(f"  note: {note}")
        click.echo(f"{report.verdict} ({report.duration_s:.1f} s)")
    sys.exit({"failed": 2, "inconclusive": 3, "different": 1}.get(report.verdict, 0))


@main.command()
@click.argument("file", required=False)
@click.option(
    "--check",
    type=click.Path(exists=True, dir_okay=False),
    help="Compare this config with the history. Exits 1 if something looks wrong.",
)
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def schema(root: str | None, file: str | None, check: str | None, as_json: bool) -> None:
    """Show what a recorded config FILE looks like: types, tuned keys, constant keys."""
    led = _open(root)
    found = led.schema(file)
    if not found:
        raise click.ClickException(
            f"no recorded config {file or ''}".rstrip() + "; record one with `snapshot --config`"
        )
    if check:
        if len(found) > 1:
            raise click.ClickException(f"say which file to compare with: {', '.join(found)}")
        path = Path(check)
        try:
            tree = load_config(path.read_bytes(), path.suffix)
        except ConfigParseError as exc:
            raise click.ClickException(str(exc)) from None
        findings = check_config(next(iter(found.values())), tree)
        for f in findings:
            click.echo(f"{f.level:<5}  {f.key}: {f.message}")
        if not findings:
            click.echo("nothing unusual")
        sys.exit(1 if any(f.level == "error" for f in findings) else 0)
    if as_json:
        click.echo(json.dumps({k: v.to_dict() for k, v in found.items()}, indent=2, default=str))
        return
    for s in found.values():
        click.echo(f"{s.file}  {s.versions} version(s) in {s.snapshots} snapshot(s)")
        constant = set(s.constant())
        for info in s.keys.values():
            kind = "|".join(sorted(info.types))
            if info.key in constant:
                note = f"always {info.values[0]!r}"
            elif info.distinct > 1:
                note = f"{info.distinct} values"
                if info.low is not None:
                    note += f", {info.low:g} to {info.high:g}"
            else:
                note = f"{info.values[0]!r}"
            if info.present < s.versions:
                note += f", in {info.present} of {s.versions} versions"
            click.echo(f"  {info.key:<32} {kind:<12} {note}")


@main.command()
@click.argument("ref")
@click.argument("url")
@click.option(
    "--defaults",
    type=click.Path(exists=True, dir_okay=False),
    help="Config file with the program's defaults.",
)
@click.option("--no-packages", is_flag=True, help="Skip Python and package versions.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def drift(
    root: str | None, ref: str, url: str, defaults: str | None, no_packages: bool, as_json: bool
) -> None:
    """Check that the service at URL is running exactly what snapshot REF holds.

    Exits 0 when it is, 1 when anything differs and 2 when the service cannot be asked.
    """
    led = _open(root)
    try:
        report = led.drift(ref, url, defaults, packages=not no_packages)
    except (LookupError, DriftError, ConfigParseError) as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(2)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2))
    else:
        for line in report.differences:
            click.echo(f"~ {line}")
        for line in report.unchecked:
            click.echo(f"? {line}")
        if report.matches:
            click.echo(f"= {', '.join(report.matches)}")
        state = "in sync with" if report.in_sync else "drifted from"
        click.echo(f"service is {state} {report.snapshot[:12]}")
    sys.exit(0 if report.in_sync else 1)


@main.command()
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def delete(root: str | None, refs: tuple[str, ...]) -> None:
    """Delete snapshots. Their files stay stored until `ledger gc`."""
    led = _open(root)
    for ref in refs:
        try:
            click.echo(f"deleted {led.delete(ref)[:12]}")
        except (LedgerError, LookupError) as exc:
            raise click.ClickException(str(exc)) from None


@main.command()
@click.option("--dry-run", is_flag=True, help="Only say what would be removed.")
@click.pass_obj
def gc(root: str | None, dry_run: bool) -> None:
    """Remove stored files that no snapshot needs."""
    led = _open(root)
    try:
        r = led.gc(dry_run)
    except LedgerError as exc:
        raise click.ClickException(str(exc)) from None
    verb = "would remove" if dry_run else "removed"
    click.echo(f"{verb} {r.objects} object(s), {_human_size(r.bytes)}; kept {r.kept}")
    if r.leftovers:
        click.echo(f"{verb} {r.leftovers} leftover(s) of interrupted commands")


@main.command()
@click.pass_obj
def check(root: str | None) -> None:
    """Re-read everything the snapshots refer to. Exits 1 if anything is missing or damaged."""
    report = _open(root).check()
    for problem in report.problems:
        click.echo(problem)
    click.echo(
        f"{report.snapshots} snapshot(s), {report.files} file(s), {report.objects} object(s): "
        + ("all sound" if report.ok else f"{len(report.problems)} problem(s)")
    )
    sys.exit(0 if report.ok else 1)


@contextlib.contextmanager
def _remote_errors() -> Iterator[None]:
    try:
        yield
    except (RemoteError, LedgerError, LookupError) as exc:
        raise click.ClickException(str(exc)) from None


@main.command()
@click.argument("remote")
@click.argument("refs", nargs=-1)
@click.pass_obj
def push(root: str | None, remote: str, refs: tuple[str, ...]) -> None:
    """Upload snapshots to REMOTE (s3://bucket/prefix). All of them unless REFS are given."""
    with _remote_errors():
        r = _open(root).push(remote, refs)
    click.echo(
        f"pushed {len(r.snapshots)} snapshot(s), {r.objects} new object(s), "
        f"{_human_size(r.bytes)}; {r.already_there} already there"
    )


@main.command()
@click.argument("remote")
@click.argument("refs", nargs=-1)
@click.pass_obj
def pull(root: str | None, remote: str, refs: tuple[str, ...]) -> None:
    """Download snapshots from REMOTE (s3://bucket/prefix). All of them unless REFS are given."""
    with _remote_errors():
        r = _open(root).pull(remote, refs)
    click.echo(
        f"pulled {len(r.snapshots)} snapshot(s), {r.objects} new object(s), "
        f"{_human_size(r.bytes)}; {r.already_there} already here"
    )


@main.group()
def remote() -> None:
    """List, delete and collect snapshots in an S3 bucket."""


@remote.command("log")
@click.argument("address")
def remote_log(address: str) -> None:
    """List the snapshots at ADDRESS."""
    with _remote_errors():
        for m in Remote(address).manifests():
            _print_log_line(m.snapshot)


@remote.command("delete")
@click.argument("address")
@click.argument("refs", nargs=-1, required=True)
def remote_delete(address: str, refs: tuple[str, ...]) -> None:
    """Delete snapshots at ADDRESS. Their files stay until `ledger remote gc`."""
    with _remote_errors():
        for ref in refs:
            click.echo(f"deleted {Remote(address).delete(ref)[:12]}")


@remote.command("gc")
@click.argument("address")
@click.option("--dry-run", is_flag=True, help="Only say what would be removed.")
def remote_gc(address: str, dry_run: bool) -> None:
    """Remove files at ADDRESS that no snapshot there needs."""
    with _remote_errors():
        r = Remote(address).gc(dry_run)
    verb = "would remove" if dry_run else "removed"
    click.echo(f"{verb} {r.objects} object(s), {_human_size(r.bytes)}; kept {r.kept}")


def _print_recorded(snap: Snapshot) -> None:
    click.echo(f"snapshot {snap.short_id}")
    for axis in AXES:
        rec = snap.axes.get(axis)
        if rec:
            click.echo(
                f"  {axis:<7} {rec.root:<30} {rec.files} file(s), {_human_size(rec.bytes)}, "
                f"{rec.hash[:12]}"
            )
    env = snap.environment
    commit = (env.git_commit or "no git")[:12] + (" (dirty)" if env.git_dirty else "")
    click.echo(f"  git     {commit}")
    click.echo(f"  python  {env.python_version}, {len(env.packages)} packages")
    if snap.run:
        click.echo(f"  command {shlex.join(snap.run.command)} ({snap.run.duration_s:.1f} s)")
    if snap.tags:
        click.echo(f"  tags    {', '.join(snap.tags)}")


@main.command()
@click.option("--limit", "-n", type=int, default=None, help="Show at most N snapshots.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def log(root: str | None, limit: int | None, as_json: bool) -> None:
    """List snapshots, newest first."""
    led = _open(root)
    snaps = led.log(limit)
    if as_json:
        click.echo(json.dumps([s.to_dict() for s in snaps], indent=2))
        return
    if not snaps:
        click.echo("no snapshots yet; run `ledger snapshot --data ... --model ... --config ...`")
        return
    for s in snaps:
        _print_log_line(s)


def _print_log_line(s: Snapshot) -> None:
    axes = " ".join(f"{a}={s.axes[a].hash[:8]}" for a in AXES if a in s.axes)
    tags = f"  [{', '.join(s.tags)}]" if s.tags else ""
    commit = (s.environment.git_commit or "-")[:8]
    click.echo(f"{s.short_id}  {_when(s.created_at)}  git={commit}  {axes}{tags}")
    if s.message:
        click.echo(f"    {s.message}")


@main.command()
@click.argument("ref", default="HEAD")
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def show(root: str | None, ref: str, as_json: bool) -> None:
    """Show one snapshot with every file it recorded."""
    led = _open(root)
    try:
        snap = led.get(ref)
    except LookupError as exc:
        raise click.ClickException(str(exc)) from None
    entries = led.entries(snap.id)
    if as_json:
        d = snap.to_dict()
        d["entries"] = [e.__dict__ for e in entries]
        click.echo(json.dumps(d, indent=2))
        return
    click.echo(f"snapshot {snap.id}")
    click.echo(f"created  {_when(snap.created_at)}")
    click.echo(f"parent   {snap.parent or '-'}")
    if snap.tags:
        click.echo(f"tags     {', '.join(snap.tags)}")
    if snap.message:
        click.echo(f"message  {snap.message}")
    env = snap.environment
    click.echo(
        f"git      {env.git_commit or '-'} branch={env.git_branch or '-'} dirty={env.git_dirty}"
    )
    click.echo(f"python   {env.python_version}  packages={len(env.packages)}")
    if snap.run:
        click.echo(f"command  {shlex.join(snap.run.command)} ({snap.run.duration_s:.1f} s)")
    for past in led.db.verifications(snap.id)[:1]:
        click.echo(f"verified {past['verdict']} on {past['at']} in {past['where']}")
    click.echo(f"os       {env.os}")
    click.echo(f"cpu      {env.cpu}")
    for axis in AXES:
        rec = snap.axes.get(axis)
        if not rec:
            continue
        click.echo(f"\n{axis} ({rec.root}, {rec.kind}) {rec.hash}")
        for e in entries:
            if e.axis == axis:
                click.echo(f"  {e.hash[:12]}  {_human_size(e.size):>9}  {e.path}")


@main.command()
@click.argument("a")
@click.argument("b", default="HEAD")
@click.option(
    "--defaults",
    type=click.Path(exists=True, dir_okay=False),
    help="Config file with the program's defaults; keys left unset count as set to these.",
)
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def diff(root: str | None, a: str, b: str, defaults: str | None, as_json: bool) -> None:
    """Show what changed between snapshots A and B on every axis."""
    led = _open(root)
    try:
        d = led.diff(a, b, defaults)
    except (LookupError, ConfigParseError) as exc:
        raise click.ClickException(str(exc)) from None
    if as_json:
        click.echo(json.dumps(d, indent=2))
        return
    click.echo(_render_diff(d))


def _render_diff(d: dict[str, Any]) -> str:
    lines = [f"diff {d['a'][:12]} -> {d['b'][:12]}"]
    for axis in AXES:
        ax = d[axis]
        root_a, root_b = ax["root"]["a"], ax["root"]["b"]
        if root_a is None and root_b is None:
            continue
        label = root_b if root_b is not None else root_a
        if root_a is None:
            state = "added"
        elif root_b is None:
            state = "removed"
        elif ax["same"]:
            state = "unchanged"
        else:
            state = (
                f"{len(ax['changed_files'])} changed, {len(ax['added'])} added, "
                f"{len(ax['removed'])} removed, {ax['unchanged']} unchanged"
            )
        lines.append(f"{axis:<7} {label:<28} {state}")
        for c in ax["changed_files"]:
            lines.append(
                f"  ~ {c['path']}  {_human_size(c['a']['size'])} -> {_human_size(c['b']['size'])}"
            )
        for c in ax["added"]:
            lines.append(f"  + {c['path']}  {_human_size(c['size'])}")
        for c in ax["removed"]:
            lines.append(f"  - {c['path']}  {_human_size(c['size'])}")
        for key_change in ax.get("keys", []):
            lines.append("  " + _render_key_change(key_change))
    env = d["environment"]
    if env["same"]:
        lines.append(f"{'env':<7} {'':<28} unchanged")
    else:
        lines.append(f"{'env':<7} {'':<28} changed")
        for key, val in env.items():
            if key in ("packages", "same"):
                continue
            lines.append(f"  ~ {key}: {val['a']} -> {val['b']}")
        pk = env["packages"]
        for name, ver in pk["added"].items():
            lines.append(f"  + package {name}=={ver}")
        for name, ver in pk["removed"].items():
            lines.append(f"  - package {name}=={ver}")
        for name, ver in pk["changed"].items():
            lines.append(f"  ~ package {name} {ver['a']} -> {ver['b']}")
    if d["tags"]["added"] or d["tags"]["removed"]:
        plus = " ".join("+" + t for t in d["tags"]["added"])
        minus = " ".join("-" + t for t in d["tags"]["removed"])
        lines.append(f"{'tags':<7} {'':<28} {' '.join(x for x in (plus, minus) if x)}")
    return "\n".join(lines)


def _render_key_change(kc: dict[str, Any]) -> str:
    op = kc["op"]
    if op == "added":
        return f"+ {kc['file']}:{kc['key']} = {kc['new']!r} ({kc['new_type']})"
    if op == "removed":
        return f"- {kc['file']}:{kc['key']} = {kc['old']!r} ({kc['old_type']})"
    if op == "renamed":
        return f"> {kc['file']}:{kc['old_key']} renamed to {kc['key']} = {kc['new']!r}"
    old = f"{kc['old']!r}" + (" [default]" if kc["old_is_default"] else "")
    new = f"{kc['new']!r}" + (" [default]" if kc["new_is_default"] else "")
    if op == "type_changed":
        old += f" ({kc['old_type']})"
    return f"~ {kc['file']}:{kc['key']} = {old} -> {new} ({kc['new_type']})"


@main.command()
@click.argument("ref")
@click.option("--into", type=click.Path(file_okay=False), default=None, help="Restore under DIR.")
@click.option("--axis", multiple=True, type=click.Choice(AXES), help="Only these axes.")
@click.option("--force", is_flag=True, help="Overwrite files that differ from the snapshot.")
@click.pass_obj
def checkout(
    root: str | None, ref: str, into: str | None, axis: tuple[str, ...], force: bool
) -> None:
    """Restore the files of snapshot REF to where they were, or under --into."""
    led = _open(root)
    try:
        report = led.checkout(ref, into=into, axes=axis or None, force=force)
    except (LedgerError, LookupError) as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"checked out {report.snapshot[:12]} into {report.into}")
    for p in report.restored:
        click.echo(f"  restored  {p}")
    if report.unchanged:
        click.echo(f"  {len(report.unchanged)} file(s) already matched")
    for p in report.extra:
        click.echo(f"  extra     {p}  (not in snapshot, left in place)")


@main.command()
@click.argument("hash_prefix")
@click.pass_obj
def uses(root: str | None, hash_prefix: str) -> None:
    """List snapshots whose data, model or config has this content hash."""
    led = _open(root)
    rows = led.lineage(hash_prefix)
    if not rows:
        click.echo(f"no snapshot uses a hash starting with {hash_prefix}")
        sys.exit(1)
    for sid, axis, path in rows:
        click.echo(f"{sid[:12]}  {axis:<7} {path}")


@main.command()
@click.argument("path")
@click.pass_obj
def history(root: str | None, path: str) -> None:
    """List every snapshot that recorded PATH, with the hash it had each time."""
    led = _open(root)
    rows = led.history(path)
    if not rows:
        click.echo(f"no snapshot recorded {path}")
        sys.exit(1)
    prev = None
    for sid, created, digest, size in rows:
        mark = " " if prev is None or prev == digest else "*"
        click.echo(f"{sid[:12]}  {_when(created)}  {digest[:12]}  {_human_size(size):>9} {mark}")
        prev = digest
    click.echo("* = differs from the newer snapshot above it")


@main.command()
@click.pass_obj
def status(root: str | None) -> None:
    """Show where the ledger is and how much it stores."""
    led = _open(root)
    stats = led.store.stats()
    head = led.db.head()
    click.echo(f"ledger   {led.dir}")
    click.echo(f"snapshots {led.db.count()}  head={head[:12] if head else '-'}")
    click.echo(f"objects  {stats['objects']}  ({_human_size(stats['bytes'])})")
    click.echo(f"db       {_human_size(Path(led.db.path).stat().st_size)}")


if __name__ == "__main__":
    main()
