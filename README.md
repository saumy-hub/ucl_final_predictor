# UCL Final Predictor

A football match prediction system for the UEFA Champions League Final, built with Python and scikit-learn. Combines a **Poisson goal model** and a **Random Forest classifier** into a calibrated ensemble that outputs win probabilities, draw probability, and a full scoreline matrix.

Built for the 2025-26 UCL Final: **PSG vs Arsenal, May 30 2026**.

---

## How It Works

The model has two independent components that vote on the outcome:

**Poisson Goal Model**
Fits attack (α) and defence (β) strength parameters for every team across 10 seasons of UCL knockout data via maximum likelihood estimation. For any matchup it computes expected goals λ for each team, generates a 7×7 scoreline probability matrix, then runs 500,000 Monte Carlo simulations to produce win/draw/loss probabilities that account for extra time and penalties.

```
λ_home = exp( α_home − β_away + γ )
λ_away = exp( α_away − β_home     )
```

**Random Forest Classifier**
Trained on 15 engineered features including goal and xG differentials, exponential decay form scores, injury penalty scalars, and bookmaker-implied probabilities. Calibrated via isotonic regression. Pure scikit-learn — no XGBoost or SHAP required.

**Ensemble**
Blend weights between the two models are optimised on a backtest of past UCL Finals by minimising Brier score. Bookmaker market probability enters at 15% as a prior.

---

## Output

Running the script produces three plots and a console prediction report:

| File | Description |
|---|---|
| `ucl_scoreline_heatmap.png` | 7×7 Poisson scoreline probability matrix |
| `ucl_dashboard.png` | 6-panel figure: win probs, model breakdown, form, injuries, backtest accuracy, expected goals |
| `ucl_feature_importance.png` | RF feature importances + matchup differential chart |

Console output example:
```
  Poisson    → PSG 47.3%   Arsenal 26.1%  (draw 90': 26.6%)
  RandForest → PSG 51.2%   Arsenal 48.8%
  ───────────────────────────────────────────
  ENSEMBLE   → PSG 53.8%   Arsenal 46.2%
  PREDICTED WINNER : PSG  (confidence: moderate)
```

---

## Quickstart

### 1. Get a free API token

Register at [football-data.org/client/register](https://www.football-data.org/client/register). Takes 2 minutes, no credit card. You'll receive a token by email.

### 2. Install dependencies

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn requests
```

Requires **Python 3.10+**.

### 3. Configure and run

Open `predictor.py` and edit the configuration block at the top:

```python
API_TOKEN = "your_token_here"

HOME_TEAM = "Paris Saint-Germain FC"   # use exact API name
AWAY_TEAM = "Arsenal FC"

ODDS = {
    HOME_TEAM: 2.10,   # decimal odds from Oddschecker
    "draw":    3.40,
    AWAY_TEAM: 3.60,
}

FORM = {
    HOME_TEAM: ["W","W","D","W","W","W","D","W","W","W"],  # most recent first
    AWAY_TEAM: ["W","D","W","W","L","W","W","D","W","W"],
}

INJURIES = {
    HOME_TEAM: {"first_choice_gk_out": 0, "key_cb_out": 0, "key_cm_out": 0,
                "key_attacker_out": 0, "n_starters_suspended": 0},
    AWAY_TEAM: {"first_choice_gk_out": 0, "key_cb_out": 0, "key_cm_out": 0,
                "key_attacker_out": 0, "n_starters_suspended": 0},
}
```

Then run:

```bash
python predictor.py
```

The first run fetches ~10 seasons of data from the API (~60 seconds on the free tier) and caches it to `ucl_matches_cache.json`. Every subsequent run loads from cache instantly. Delete the cache file to force a fresh fetch.

---

## Pre-match Update Checklist

Update these three things before running on match day:

| What | Where to get it | When |
|---|---|---|
| `ODDS` | [Oddschecker](https://oddschecker.com) — Champions League Final, 90-min result | 2h before kickoff |
| `FORM` | [Sofascore](https://sofascore.com) — team page, Form tab, last 10 matches | Evening before |
| `INJURIES` | [Transfermarkt](https://transfermarkt.com) — Injuries & Suspensions page | 2h before kickoff |

---

## Features Used by the Random Forest

| Feature | Description |
|---|---|
| `att_diff` | Home avg goals scored minus away |
| `xg_att_diff` | Same using expected goals |
| `def_diff` | Away avg conceded minus home |
| `xg_def_diff` | Same using xGA |
| `gd_diff` | Goal difference per game differential |
| `clean_sheet_diff` | Clean sheet rate differential |
| `scoring_rate_diff` | Scoring rate differential |
| `home_avg_scored` | Absolute home attack strength |
| `away_avg_scored` | Absolute away attack strength |
| `home_xg` / `away_xg` | xG per game (falls back to goals if unavailable) |
| `market_home_prob` | Bookmaker implied probability (overround removed) |
| `form_diff` | Exponential decay form score differential (half-life = 3 matches) |
| `home_form` / `away_form` | Individual form scores |
| `injury_diff` | Net squad availability advantage |

---

## Data Source

Match data is fetched from the [football-data.org](https://www.football-data.org) API v4 (free tier). The following UCL knockout stages are included: `LAST_16`, `QUARTER_FINALS`, `SEMI_FINALS`, `FINAL`. Seasons covered: 2015-16 through 2024-25.

The free tier does not provide xG data — the model falls back to actual goals for xG features gracefully.

---

## Reusing for Future Seasons or Other Competitions

To predict a different final, update `HOME_TEAM`, `AWAY_TEAM`, and the pre-match dicts. Team names must match the football-data.org API exactly — if the script can't find a team it will print all available names for you to copy.

To add seasons, extend the `SEASONS` list and delete the cache file to trigger a fresh fetch.

---

## Limitations

- Penalty shootout is modelled as 50/50 — does not account for specialist advantage
- Training set is ~200 knockout matches across 10 seasons, which is small for ML
- xG not available on the free API tier — falls back to goals
- Injury flags are binary per position, not weighted by minutes or replacement quality

---

## Dependencies

```
pandas
numpy
scipy
scikit-learn >= 1.5
matplotlib
seaborn
requests
```

No XGBoost, no SHAP, no paid APIs.

---

## License

MIT
