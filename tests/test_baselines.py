import numpy as np
import pandas as pd

from reservoir import evaluate
from reservoir.models.baselines import Climatology, Persistence
from reservoir.rollout import roll_forward


def test_roll_forward_spills_at_full_and_stops_at_empty():
    assert roll_forward(99.0, np.array([0.5, 2.0, -1.0])).tolist() == [99.5, 100.0, 99.0]
    assert roll_forward(1.0, np.array([-3.0, 0.5])).tolist() == [0.0, 0.5]


def test_climatology_learns_only_from_training_years():
    days = pd.date_range("2001-01-01", "2006-12-31")
    change = pd.Series(np.where(days.year <= 2004, -0.1, 5.0), index=days)
    level = pd.Series(50.0, index=days)
    model = Climatology(level, change, train_end="2004-12-31")
    path = model(pd.Timestamp("2005-03-01"))
    assert len(path) == 90
    assert np.isclose(path[-1], 50.0 - 0.1 * 90)


def test_path_errors_respects_last_target():
    days = pd.date_range("2022-01-01", "2022-12-31")
    level = pd.Series(np.linspace(60, 40, len(days)), index=days)
    starts = evaluate.origins("2022-01-01", "2022-12-31", level, step_days=30)
    errors = evaluate.path_errors(Persistence(level), starts, level, last_target="2022-06-30")
    assert (errors["origin"] + pd.to_timedelta(errors["horizon"], unit="D")).max() <= pd.Timestamp("2022-06-30")
    summary = evaluate.summarise(errors)
    assert (summary["bias"] > 0).all()  # the level falls, so "no change" is too high


def test_crps_of_one_member_is_the_absolute_error():
    assert evaluate.crps_ensemble(np.array([42.0]), 40.0) == 2.0
    # Two members at 0 and 2, outcome 1: mean distance 1, mean pair distance 1.
    assert evaluate.crps_ensemble(np.array([0.0, 2.0]), 1.0) == 0.5
