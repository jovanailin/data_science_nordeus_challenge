# Predicting league rank in Top Eleven

My solution to the Nordeus data science challenge: given what is known about a football
club before the season starts, predict where it finishes in its league (1 = champion,
14 = last). The metric is mean absolute error (MAE).

For a guided tour with charts, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## The idea that made the difference

Every league has exactly 14 clubs and the target is the rank *inside that league*. A squad
with 5 stars wins a weak league and finishes last in a strong one. So the model should not
only see a club's own numbers, it should see how the club compares with its 13 rivals.

For each number (squad quality, training, activity, spending...) the package adds two
league-relative features: the z-score inside the league and the position inside the league.
Same model, same data, over 20% lower error.

## Results

5-fold cross-validation on the training season. Whole leagues are held out together.

| Approach | Features | MAE, decimal score | MAE, rounded | MAE, each rank once per league |
|---|---|---|---|---|
| Always predict the middle (7.5) | none | 3.500 | 3.500 | n/a |
| Sort the league by squad stars | 1 column | n/a | n/a | 2.347 |
| Ridge regression | raw | 2.610 | 2.603 | 2.693 |
| Random forest (first version's model) | raw | 2.385 | 2.375 | 2.386 |
| Gradient boosting | raw | 2.354 | 2.343 | 2.323 |
| Ridge regression | raw + league-relative | 1.948 | 1.936 | 2.006 |
| **Gradient boosting** | **raw + league-relative** | 1.852 | **1.839** | 1.906 |

Three things worth noticing:

- **A complex model matches the baseline model.** Sorting each league by squad stars
  gives 2.35. A random forest on all raw columns gives 2.34.
- **Features beat models.** A plain linear model with league-relative features (1.94) beats
  gradient boosting on raw features (2.34).
- **Forcing each rank to appear once per league makes MAE worse** (1.91 vs 1.84), although
  it matches how a real league table looks. A model that is unsure says "about 6th", and
  under MAE that cautious answer costs less than committing to a full ordering.

## Run it

    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"

    pytest                          # 7 tests, about 2 seconds
    python -m league_rank.evaluate  # the table above -> reports/results.md
    python -m league_rank.predict   # trains on season 173 -> predictions.csv

## Layout

    data/                    jobfair_train.csv (season 173), jobfair_test.csv (season 174)
    src/league_rank/
        data.py              loading
        features.py          raw and league-relative features
        models.py            models, and three ways to turn a score into a rank
        evaluate.py          cross-validated comparison
        predict.py           final model and predictions.csv
    tests/                   checks for leakage and feature correctness
    reports/                 results table
    notebooks/               walkthrough.ipynb: the package run step by step, with outputs
    predictions.csv          predicted ranks for season 174
