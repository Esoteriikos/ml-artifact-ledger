from click.testing import CliRunner

import ledger
from ledger.cli import main


def test_version_matches_cli() -> None:
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0
    assert ledger.__version__ in result.output
