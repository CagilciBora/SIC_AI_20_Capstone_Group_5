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


def _falling_record():
    days = pd.date_range("2023-01-01", periods=120)
    return pd.Series(np.linspace(60.0, 0.5, 120), index=days)  # 30.0 on 2 March, first below 30% on 3 March


def test_warning_table_marks_events_and_unknown_windows():
    record = _falling_record()
    early, late = pd.Timestamp("2023-01-05"), pd.Timestamp("2023-04-20")
    paths = {early: np.tile(np.linspace(58, 20, 90), (4, 1)), late: np.full((4, 90), 50.0)}
    table = evaluate.warning_table(paths, record).set_index(["origin", "horizon"])
    assert table.loc[(early, 30), "event"] == 0.0 and table.loc[(early, 30), "probability"] == 0.0
    assert table.loc[(early, 90), "event"] == 1.0 and table.loc[(early, 90), "probability"] == 1.0
    assert table.loc[(late, 30), "event"] == 1.0  # already below: the window is below too


def test_lead_time_counts_back_to_the_start_of_the_unbroken_alarm():
    record = _falling_record()
    crossing = evaluate.crossings(record)
    assert crossing == [pd.Timestamp("2023-03-03")]
    origins = pd.date_range("2023-01-01", "2023-03-02")
    # Alarm on from 10 February, except a single quiet day on 20 February.
    probability = np.where(origins >= "2023-02-10", 0.9, 0.1)
    probability[origins == pd.Timestamp("2023-02-20")] = 0.1
    table = pd.DataFrame({"origin": origins, "horizon": 90, "probability": probability})
    lead = evaluate.lead_times(table, record, alarm_at=0.5).iloc[0]
    assert lead["lead_days"] == 10  # 21 February to 3 March
    assert lead["first_alarm_days"] == 21  # 10 February to 3 March
