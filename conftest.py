"""pytest configuration: markers and shared fixtures."""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "live: marks tests that require live API keys and optional framework installs",
    )
