"""Command line entry point: ``ledger``."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import click

from ledger import __version__
from ledger.api import Ledger, LedgerError
from ledger.configdiff import ConfigParseError
from ledger.models import AXES, Snapshot


def _open(root: str | None) -> Ledger:
    try:
        return Ledger.find(root)
    except (LedgerError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from None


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
    click.echo(f"{s.short_id}  {s.created_at}  git={commit}  {axes}{tags}")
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
    click.echo(f"created  {snap.created_at}")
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
        click.echo(f"{sid[:12]}  {created}  {digest[:12]}  {_human_size(size):>9} {mark}")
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
