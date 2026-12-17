"""Shared benign factory fixtures; CLI tests import the callable helpers directly."""

import pytest

from tests.extract import calibration_helpers


@pytest.fixture
def benign_file():
    return calibration_helpers.benign_file


@pytest.fixture
def actual_for():
    return calibration_helpers.actual_for


@pytest.fixture
def block():
    return calibration_helpers.block


@pytest.fixture
def inspect_report():
    return calibration_helpers.inspect_report


@pytest.fixture
def measured():
    return calibration_helpers.measured
