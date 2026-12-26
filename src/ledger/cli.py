"""Command line entry point: `ledger`."""

from __future__ import annotations

import click

from ledger import __version__


@click.group()
@click.version_option(__version__, prog_name="ledger")
def main() -> None:
    """Version data, model, config, code and environment as one snapshot."""


if __name__ == "__main__":
    main()
