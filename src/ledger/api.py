"""Public API. Filled in with the content store and ledger in the next steps."""

from __future__ import annotations


class Ledger:
    """A ledger rooted at a directory containing `.ledger/`."""


def init(root: str | None = None) -> Ledger:
    raise NotImplementedError


def snapshot(**kwargs):
    raise NotImplementedError


def diff(a: str, b: str, **kwargs):
    raise NotImplementedError


def checkout(snapshot_id: str, **kwargs):
    raise NotImplementedError


def log(**kwargs):
    raise NotImplementedError
