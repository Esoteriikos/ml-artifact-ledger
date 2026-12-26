import os

import pytest

NEEDS = {"docker": "LEDGER_TEST_DOCKER", "s3": "LEDGER_TEST_S3_ENDPOINT"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for marker, variable in NEEDS.items():
            if item.get_closest_marker(marker) and not os.environ.get(variable):
                item.add_marker(pytest.mark.skip(reason=f"{variable} is not set"))
