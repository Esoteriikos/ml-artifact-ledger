"""Is a running service still the snapshot it was deployed from?

The files on a server say what it would load next time, not what it is using now. So the
service itself reports: it registers each input as it loads it, and answers with the
hashes from that moment and the config values it holds in memory right now.

In the service::

    from ledger.drift import Loaded

    loaded = Loaded()
    weights = np.load(loaded.model("model.npz"))
    settings = loaded.config("config.yaml")
    loaded.serve(port=8777)

From anywhere that has the ledger::

    ledger drift v3 http://service:8777/ledger
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ledger import configdiff, environment
from ledger.store import hash_file

if TYPE_CHECKING:
    from ledger.api import Ledger

FORMAT = 1
HIDDEN = ("*password*", "*passwd*", "*secret*", "*token*", "*api_key*", "*apikey*", "*credential*")


class DriftError(Exception):
    """The service could not be asked. The message says what to do next."""


class Loaded:
    """What a running process has loaded, for :func:`compare` to check.

    Config keys matching ``hide`` are reported by name only, never by value.
    """

    def __init__(self, hide: Sequence[str] = HIDDEN) -> None:
        self._hide = tuple(hide)
        self._files: dict[str, dict[str, str]] = {}
        self._config: Any = None
        self._has_config = False
        self._packages = environment.installed_packages()
        self._python = environment.python_version()
        self._server: ThreadingHTTPServer | None = None

    def model(self, path: Path | str) -> Path:
        """Hash a model file or folder and return its path, to be loaded straight away."""
        return self._add("model", Path(path))

    def data(self, path: Path | str) -> Path:
        """Hash a data file or folder and return its path, to be loaded straight away."""
        return self._add("data", Path(path))

    def _add(self, axis: str, path: Path) -> Path:
        self._files[axis] = file_hashes(path)
        return path

    def config(self, source: Path | str | dict[str, Any]) -> Any:
        """Register the live config. Returns the parsed values when given a path.

        The object itself is kept, so a value changed later in memory shows up as drift.
        """
        if isinstance(source, dict):
            self._config = source
        else:
            path = Path(source)
            self._config = configdiff.load_config(path.read_bytes(), path.suffix)
        self._has_config = True
        return self._config

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "format": FORMAT,
            "files": self._files,
            "python_version": self._python,
            "packages": self._packages,
        }
        if self._has_config:
            leaves = configdiff.flatten(self._config)
            hidden = sorted(
                k for k in leaves if any(fnmatch(k.lower(), pattern) for pattern in self._hide)
            )
            out["config"] = {k: v for k, v in leaves.items() if k not in hidden}
            out["hidden"] = hidden
        return out

    def serve(self, port: int = 8777, host: str = "127.0.0.1") -> int:
        """Answer GET /ledger in a background thread. Returns the port in use."""
        loaded = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?")[0] != "/ledger":
                    self.send_error(404)
                    return
                body = json.dumps(loaded.report(), default=str).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self._server.server_address[1]

    def close(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def file_hashes(path: Path) -> dict[str, str]:
    """Hash of a file under its own name, or of every file in a folder by relative path."""
    if path.is_file():
        return {path.name: hash_file(path)}
    if not path.is_dir():
        raise FileNotFoundError(path)
    out = {}
    for folder, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            file = Path(folder) / name
            out[file.relative_to(path).as_posix()] = hash_file(file)
    return dict(sorted(out.items()))


@dataclass
class DriftReport:
    snapshot: str
    differences: list[str] = field(default_factory=list)
    matches: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)

    @property
    def in_sync(self) -> bool:
        return not self.differences

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"in_sync": self.in_sync}


def fetch(url: str, timeout: float = 10.0) -> dict[str, Any]:
    if not url.startswith(("http://", "https://")):
        raise DriftError(f"{url} is not an http or https address")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            report = json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DriftError(f"could not reach {url}: {exc}") from None
    except ValueError:
        raise DriftError(f"{url} did not answer with JSON; is that the /ledger address?") from None
    if not isinstance(report, dict) or report.get("format") != FORMAT:
        raise DriftError(f"{url} did not answer with a ledger report (format {FORMAT})")
    return report


def compare(
    led: Ledger,
    ref: str,
    live: dict[str, Any],
    defaults: Path | str | None = None,
    packages: bool = True,
) -> DriftReport:
    """Compare what a service reports with a snapshot."""
    snap = led.get(ref)
    report = DriftReport(snap.id)
    for axis in ("model", "data"):
        record = snap.axes.get(axis)
        files = live.get("files", {}).get(axis)
        if record is None or files is None:
            missing = "the snapshot" if record is None else "the service's report"
            report.unchecked.append(f"{axis}: not in {missing}")
            continue
        prefix = record.root.rstrip("/") + "/"
        want = {
            (e.path.rsplit("/", 1)[-1] if record.kind == "file" else _below(e.path, prefix)): e.hash
            for e in led.entries(snap.id, axis)
        }
        if len(want) == len(files) == 1:  # one file may be deployed under another name
            files = {next(iter(want)): next(iter(files.values()))}
        problems = [f"{axis}: {n} is not loaded" for n in sorted(want.keys() - files.keys())]
        problems += [
            f"{axis}: {n} is loaded but not recorded" for n in sorted(files.keys() - want.keys())
        ]
        problems += [
            f"{axis}: {n} is {files[n][:12]}, recorded {want[n][:12]}"
            for n in sorted(want.keys() & files.keys())
            if want[n] != files[n]
        ]
        _add(report, axis, problems)
    _compare_config(led, snap.id, live, defaults, report)
    if packages:
        _compare_environment(snap.environment.to_dict(), live, report)
    return report


def _below(path: str, prefix: str) -> str:
    return path.removeprefix(prefix)


def _add(report: DriftReport, name: str, problems: list[str]) -> None:
    report.differences.extend(problems)
    if not problems:
        report.matches.append(name)


def _compare_config(
    led: Ledger,
    snapshot_id: str,
    live: dict[str, Any],
    defaults: Path | str | None,
    report: DriftReport,
) -> None:
    entries = led.entries(snapshot_id, "config")
    if "config" not in live or not entries:
        missing = "the snapshot" if not entries else "the service's report"
        report.unchecked.append(f"config: not in {missing}")
        return
    if len(entries) != 1:
        report.unchecked.append("config: the snapshot has several config files")
        return
    suffix = Path(entries[0].path).suffix
    want = configdiff.flatten(configdiff.load_config(led.read_bytes(entries[0].hash), suffix))
    have = dict(live["config"])
    hidden = set(live.get("hidden", []))
    if hidden:
        report.unchecked.append(
            f"config: values hidden by the service: {', '.join(sorted(hidden))}"
        )
        want = {k: v for k, v in want.items() if k not in hidden}
    if defaults is not None:
        path = Path(defaults)
        base = configdiff.flatten(configdiff.load_config(path.read_bytes(), path.suffix))
        base = {k: v for k, v in base.items() if k not in hidden}
        configdiff.fill_defaults(want, base)
        configdiff.fill_defaults(have, base)
    # JSON has no dates and turns them into text; compare them the same way on both sides.
    want = json.loads(json.dumps(want, default=str))
    problems = [f"config: {k} = {want[k]!r} is not set" for k in sorted(want.keys() - have.keys())]
    problems += [
        f"config: {k} = {have[k]!r} is set but not recorded"
        for k in sorted(have.keys() - want.keys())
    ]
    problems += [
        f"config: {k} is {have[k]!r}, recorded {want[k]!r}"
        for k in sorted(want.keys() & have.keys())
        if want[k] != have[k] or configdiff.type_name(want[k]) != configdiff.type_name(have[k])
    ]
    _add(report, "config", problems)


def _compare_environment(
    recorded: dict[str, Any], live: dict[str, Any], report: DriftReport
) -> None:
    """Versions of the packages both sides have. A service rarely installs all of them."""
    problems = []
    if live.get("python_version") != recorded["python_version"]:
        problems.append(
            f"python: {live.get('python_version')}, recorded {recorded['python_version']}"
        )
    want, have = recorded["packages"], live.get("packages", {})
    problems += [
        f"package: {n} {have[n]}, recorded {want[n]}"
        for n in sorted(want.keys() & have.keys())
        if want[n] != have[n]
    ]
    _add(report, "packages", problems)
