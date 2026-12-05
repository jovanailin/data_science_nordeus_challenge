import numpy as np
import pandas as pd
import pytest

from league_rank import models
from league_rank.data import GROUP, LEAGUE_SIZE, TARGET, load_test, load_train
from league_rank.features import raw_features, relative_features


@pytest.fixture(scope="module")
def train():
    return load_train()


def test_every_league_has_each_rank_once(train):
    ranks = train.groupby(GROUP)[TARGET].apply(sorted)
    assert all(r == list(range(1, LEAGUE_SIZE + 1)) for r in ranks)


def test_features_are_numeric_and_complete(train):
    for build in (raw_features, relative_features):
        X = build(train)
        assert len(X) == len(train)
        assert not X.isna().any().any()
        assert all(np.issubdtype(t, np.number) for t in X.dtypes)


def test_train_and_test_get_the_same_columns(train):
    assert list(relative_features(train)) == list(relative_features(load_test()))


def test_features_do_not_use_target_or_identifiers(train):
    cols = set(relative_features(train))
    assert not cols & {TARGET, "club_id", "league_id", "season"}
    shuffled = train.assign(**{TARGET: train[TARGET].sample(frac=1, random_state=0).values})
    pd.testing.assert_frame_equal(relative_features(train), relative_features(shuffled))


def test_relative_features_depend_only_on_the_clubs_league(train):
    one_league = train[train[GROUP] == train[GROUP].iloc[0]]
    alone = relative_features(one_league)
    together = relative_features(train).loc[one_league.index]
    pd.testing.assert_frame_equal(alone, together)


def test_league_position_feature():
    df = load_train().head(0)
    league = pd.DataFrame({c: [0] * 3 for c in df.columns})
    league["dynamic_payment_segment"] = "0) NonPayer"
    league["avg_stars_top_11_players"] = [4.0, 6.0, 5.0]
    X = relative_features(league)
    assert X["avg_stars_top_11_players_pos"].tolist() == [3.0, 1.0, 2.0]
    assert X["avg_stars_top_11_players_z"].tolist() == [-1.0, 1.0, 0.0]
    assert (X["tokens_stash_z"] == 0).all()  # no spread in the league -> 0, not NaN


def test_rank_conversions():
    pred = pd.Series([3.4, 3.6, 0.2, 20.0])
    league = pd.Series([1, 1, 2, 2])
    assert models.as_rounded(pred).tolist() == [3, 4, 1, 14]
    assert models.as_league_order(pred, league).tolist() == [1, 2, 1, 2]
