"""Day 02 — reshape (melt/pivot) and dtypes."""

from __future__ import annotations

import pandas as pd

value_vars = ["spend_eur", "spend_usd", "spend_gbp", "login_count"]

DAILY_METRICS = pd.DataFrame(
    {
        "user_id": [1, 1, 2, 2],
        "metric_date": ["2025-03-01", "2025-03-02", "2025-03-01", "2025-03-02"],
        "spend_eur": [10.0, None, 0.0, 5.0],
        "spend_usd": [0.0, 12.0, None, 3.0],
        "spend_gbp": [None, None, 2.0, 0.0],
        "login_count": [1, 2, 0, 4],
    }
)

EVENTS = pd.DataFrame(
    {
        "user_id": [1, 1, 1, 2, 1],
        "event_date": ["2025-03-01", "2025-03-01", "2025-03-02", "2025-03-01", "2025-03-01"],
        "metric": ["spend_eur", "login_count", "spend_usd", "spend_eur", "spend_eur"],
        "value": [10.0, 1.0, 12.0, 5.0, 3.0],
    }
)


def wide_to_long(daily_metrics: pd.DataFrame) -> pd.DataFrame:
    """Melt currency/spend columns into long form.

    Return columns: user_id, metric_date, metric, value.
    Parse metric_date to datetime.
    """
    _melted = pd.melt(
        daily_metrics,
        id_vars=["user_id", "metric_date"],
        value_vars=value_vars,
        var_name="metric",
        value_name="value",
    )

    assert len(_melted) == len(daily_metrics) * len(value_vars)

    # convert metric_date to datetime
    _melted["metric_date"] = pd.to_datetime(_melted["metric_date"])
    return _melted


def long_to_wide(events: pd.DataFrame) -> pd.DataFrame:
    """Pivot long events back toward a wide user-date frame."""
    _events = events.copy()
    _index = ["user_id", "event_date"]
    _events["event_date"] = pd.to_datetime(_events["event_date"])
    _pivoted = pd.pivot_table(
        _events,
        index=_index,
        columns="metric",
        values="value",
        aggfunc=lambda x: x.sum(min_count=1),
    )
    _pivoted.reset_index(inplace=True)
    assert len(_pivoted) == len(_events[_index].drop_duplicates())
    assert _pivoted.columns.nunique() == len(events["metric"].unique()) + len(_index)
    _pivoted.rename_axis(columns=None, inplace=True)
    return _pivoted


def total_fx_spend_per_user_day(long_df: pd.DataFrame) -> pd.DataFrame:
    """Optional follow-up: sum spend_* metrics per user_id × metric_date.

    Assumption: a NaN currency column means no activity in that currency.
    We therefore skip NaNs and return NaN only when every spend metric for a
    user-day is missing.
    """
    spend_rows = long_df[long_df["metric"].str.startswith("spend_")]
    summed = (
        spend_rows.groupby(["user_id", "metric_date"])
        .agg({"value": lambda x: x.sum(min_count=1)})
        .reset_index()
    )
    summed.rename(columns={"value": "raw_spend_sum_unconverted"}, inplace=True)
    return summed


if __name__ == "__main__":
    print(DAILY_METRICS.dtypes)
    print(wide_to_long(DAILY_METRICS).dtypes)
    print(wide_to_long(DAILY_METRICS))
    print(long_to_wide(EVENTS))

    long_df = wide_to_long(DAILY_METRICS)
    long_df = long_df.rename(columns={"metric_date": "event_date"})
    back = long_to_wide(long_df)

    expected = DAILY_METRICS.rename(columns={"metric_date": "event_date"}).copy()
    expected["event_date"] = pd.to_datetime(expected["event_date"])
    cols = ["user_id", "event_date", *value_vars]
    pd.testing.assert_frame_equal(back[cols], expected[cols], check_dtype=False)
    print("round trip ok")

    # total fx spend per user day
    long_df = wide_to_long(DAILY_METRICS)
    result = total_fx_spend_per_user_day(long_df)
    print(result)

    expected_total = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "metric_date": ["2025-03-01", "2025-03-02", "2025-03-01", "2025-03-02"],
            "raw_spend_sum_unconverted": [10.0, 12.0, 2.0, 8.0],
        },
    ).astype({"metric_date": "datetime64[us]"})
    pd.testing.assert_frame_equal(result, expected_total)
    print("total fx spend per user day ok")

    # all-NaN case returns NaN; normal case returns the sum
    all_nan_long = pd.DataFrame(
        {
            "user_id": [1],
            "metric_date": ["2025-03-01"],
            "metric": ["spend_eur"],
            "value": [float("nan")],
        }
    )
    all_nan_long["metric_date"] = pd.to_datetime(all_nan_long["metric_date"])
    all_nan_result = total_fx_spend_per_user_day(all_nan_long)

    normal_long = pd.DataFrame(
        {
            "user_id": [1, 1],
            "metric_date": ["2025-03-01", "2025-03-01"],
            "metric": ["spend_eur", "spend_usd"],
            "value": [10.0, 5.0],
        }
    )
    normal_long["metric_date"] = pd.to_datetime(normal_long["metric_date"])
    normal_result = total_fx_spend_per_user_day(normal_long)

    expected_edge = pd.DataFrame(
        {
            "user_id": [1],
            "metric_date": ["2025-03-01"],
            "raw_spend_sum_unconverted": [float("nan")],
        }
    ).astype({"metric_date": "datetime64[us]"})
    pd.testing.assert_frame_equal(all_nan_result, expected_edge)

    expected_normal = pd.DataFrame(
        {
            "user_id": [1],
            "metric_date": ["2025-03-01"],
            "raw_spend_sum_unconverted": [15.0],
        }
    ).astype({"metric_date": "datetime64[us]"})
    pd.testing.assert_frame_equal(normal_result, expected_normal)
    print("edge cases ok")
