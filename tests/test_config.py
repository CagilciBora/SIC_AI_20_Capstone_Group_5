"""Smoke tests for the project configuration."""

from datetime import date

import pytest

from reservoir import config


def test_ten_dams_on_two_sides():
    assert len(config.DAMS) == 10
    assert len(config.dams_on(config.ANATOLIAN)) == 3
    assert len(config.dams_on(config.EUROPEAN)) == 7
    assert set(config.DAM_LABEL) == set(config.DAMS)


def test_first_capacity_period_matches_published_total():
    period = config.capacity_on(date(2010, 1, 1))
    assert set(period.m3) == set(config.DAMS)
    assert period.total_m3 == 868_683_000


def test_no_capacity_before_the_record_starts():
    with pytest.raises(ValueError):
        config.capacity_on(date(1999, 1, 1))


def test_paths_point_into_the_repository():
    assert (config.ROOT / "docs/project_brief.md").exists()
    assert config.RAW_IBB.parent == config.RAW


def test_capacity_period_changes_with_iski_resurvey():
    old = config.capacity_on(date(2024, 12, 19))
    new = config.capacity_on(date(2026, 1, 1))
    assert old.total_m3 == 868_683_000
    assert new.total_m3 == 867_891_000
    assert new.m3["Pabucdere"] < old.m3["Pabucdere"]
