"""Feature engineering.

Every league has 14 clubs and the target is the club's rank *inside its league*.
A squad with 5 stars wins a weak league and gets relegated from a strong one, so
the absolute numbers matter less than how a club compares with its 13 rivals.

Two feature sets are built here:

* ``raw_features``: the club's own numbers, as given.
* ``relative_features``: the raw ones, plus each number compared with the rest of
  the league (z-score and position inside the league).

Everything is computed from the inputs of a single league, never from the target
and never from other leagues, so the same function is safe for train and test.
"""
import numpy as np
import pandas as pd

from .data import GROUP, PAYMENT_SEGMENTS

# The club's own numbers. Identifiers (club_id, league_id), the constant season
# and the registration country/platform are left out on purpose.
BASE_FEATURES = [
    "dynamic_payment_segment",
    "cohort_season",
    "avg_age_top_11_players",
    "avg_stars_top_11_players",
    "avg_stars_top_14_players",
    "avg_training_factor_top_11_players",
    "days_active_last_28_days",
    "league_match_watched_count_last_28_days",
    "session_count_last_28_days",
    "playtime_last_28_days",
    "league_match_won_count_last_28_days",
    "training_count_last_28_days",
    "global_competition_level",
    "tokens_spent_last_28_days",
    "tokens_stash",
    "rests_stash",
    "morale_boosters_stash",
]

# Missing for ~32% of clubs. It is "no level", not "unknown level", so it gets a
# flag and a sentinel instead of a median.
SPARSE_FEATURE = "global_competition_level"


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """The club's own numbers, all numeric, no missing values."""
    out = df[BASE_FEATURES].copy()
    out["dynamic_payment_segment"] = df["dynamic_payment_segment"].map(PAYMENT_SEGMENTS)
    out["competition_level_missing"] = df[SPARSE_FEATURE].isna().astype(int)
    out[SPARSE_FEATURE] = df[SPARSE_FEATURE].fillna(-1)
    return out


def relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw features plus each one compared with the other clubs in the league.

    For every base feature ``x`` this adds:

    * ``x_z``: how many league standard deviations the club is above the league mean
    * ``x_pos``: position inside the league, 1 = highest value
    """
    out = raw_features(df)
    league = df[GROUP]
    new = {}
    for col in BASE_FEATURES:
        if col == SPARSE_FEATURE:
            continue
        values = out[col]
        grouped = values.groupby(league)
        spread = grouped.transform("std").replace(0, np.nan)
        new[f"{col}_z"] = ((values - grouped.transform("mean")) / spread).fillna(0.0)
        new[f"{col}_pos"] = grouped.rank(ascending=False, method="average")
    return pd.concat([out, pd.DataFrame(new, index=df.index)], axis=1)
