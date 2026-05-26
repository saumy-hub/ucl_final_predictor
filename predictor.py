"""
UCL Final 2025-26 Winner Prediction Model  ·  v4
=================================================
Ensemble: Poisson Goal Model + Random Forest Classifier
Target  : PSG vs Arsenal, May 30 2026

DATA SOURCE: football-data.org API v4

No XGBoost, no SHAP — uses only scikit-learn (RandomForestClassifier).
Feature importance via built-in RF mean decrease in impurity (MDI).

SETUP:
  1. Register free at https://www.football-data.org/client/register
  2. Copy your API token and paste it into API_TOKEN below
  3. pip install pandas numpy scipy scikit-learn matplotlib seaborn requests

Rate limit: 10 req/min on free tier — the fetcher respects this automatically.
"""

import warnings, time, json, os
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats   import poisson
from scipy.optimize import minimize
import requests

from sklearn.model_selection   import StratifiedKFold, cross_val_score
from sklearn.preprocessing     import StandardScaler
from sklearn.calibration       import CalibratedClassifierCV
from sklearn.metrics           import brier_score_loss
from sklearn.ensemble          import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# ══════════════════════════════════════════════════════════════════
# §0  CONFIGURATION  —  edit these before running
# ══════════════════════════════════════════════════════════════════

# ── Paste your free API token from football-data.org here ─────────
API_TOKEN = "YOUR_API_TOKEN_HERE"

HOME_TEAM = "Paris Saint-Germain FC"   # exact name as returned by the API
AWAY_TEAM = "Arsenal FC"

# Seasons to fetch (list of start-years).  Free tier covers current + past seasons.
# Each season = 1 API call.  10 seasons = 10 calls (well within free limit).
SEASONS = [2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015]

# UCL knockout stages to include
KNOCKOUT_STAGES = {
    "LAST_16", "QUARTER_FINALS", "SEMI_FINALS", "FINAL"
}

# Local cache file — avoids re-fetching on repeated runs
CACHE_FILE = "ucl_matches_cache.json"

# ── ① Bookmaker odds (decimal) for the Final ──────────────────────
ODDS = {
    HOME_TEAM: 2.10,
    "draw":    3.40,
    AWAY_TEAM: 3.60,
}

# ── ② Recent form — last 10 matches (most recent FIRST) ───────────
FORM = {
    HOME_TEAM: ["W","W","D","W","W","W","D","W","W","W"],
    AWAY_TEAM: ["W","D","W","W","L","W","W","D","W","W"],
}
FORM_HALFLIFE = 3.0

# ── ③ Injury / suspension flags (1 = confirmed absent) ────────────
INJURIES = {
    HOME_TEAM: {
        "first_choice_gk_out":   0,
        "key_cb_out":            0,
        "key_cm_out":            0,
        "key_attacker_out":      0,
        "n_starters_suspended":  0,
    },
    AWAY_TEAM: {
        "first_choice_gk_out":   0,
        "key_cb_out":            0,
        "key_cm_out":            0,
        "key_attacker_out":      0,
        "n_starters_suspended":  0,
    },
}

# ══════════════════════════════════════════════════════════════════
# §1  FOOTBALL-DATA.ORG API CLIENT
# ══════════════════════════════════════════════════════════════════

BASE_URL = "https://api.football-data.org/v4"
HEADERS  = {"X-Auth-Token": API_TOKEN}

# Free tier: 10 req/min  →  enforce 6-second gap between requests
_last_request_time = 0.0

def _get(endpoint: str, params: dict = None) -> dict:
    """Rate-limited GET wrapper for football-data.org v4."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < 6.1:
        time.sleep(6.1 - elapsed)
    url  = f"{BASE_URL}/{endpoint}"
    resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
    _last_request_time = time.time()
    if resp.status_code == 429:
        print("  [WARN] Rate limited — waiting 60 s…")
        time.sleep(60)
        return _get(endpoint, params)
    resp.raise_for_status()
    return resp.json()


def fetch_cl_season(season: int) -> list[dict]:
    """
    Fetch all UCL knockout-stage matches for a given season start-year.
    Returns list of raw match dicts from the API.
    """
    try:
        data = _get("competitions/CL/matches", params={"season": season})
        matches = data.get("matches", [])
        knockout = [
            m for m in matches
            if m.get("stage") in KNOCKOUT_STAGES
            and m.get("status") == "FINISHED"
        ]
        print(f"  {season}/{season+1}: {len(knockout)} knockout matches fetched")
        return knockout
    except requests.HTTPError as e:
        print(f"  [WARN] Season {season} fetch failed: {e}")
        return []


def fetch_all_seasons(seasons: list[int], use_cache: bool = True) -> list[dict]:
    """
    Fetch all seasons with optional JSON disk cache.
    Cache lives at CACHE_FILE — delete it to force a fresh fetch.
    """
    if use_cache and os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            cached = json.load(f)
        print(f"[API] Loaded {len(cached)} matches from cache ({CACHE_FILE})")
        return cached

    print(f"[API] Fetching {len(seasons)} UCL seasons from football-data.org…")
    print(f"      (free tier: ~6 s between requests — estimated {len(seasons)*6}s total)\n")

    all_matches = []
    for season in seasons:
        matches = fetch_cl_season(season)
        all_matches.extend(matches)

    if use_cache and all_matches:
        with open(CACHE_FILE, "w") as f:
            json.dump(all_matches, f)
        print(f"\n[API] Cached {len(all_matches)} matches → {CACHE_FILE}")

    return all_matches


def parse_api_matches(raw_matches: list[dict]) -> pd.DataFrame:
    """
    Convert raw football-data.org match dicts to the standard DataFrame schema:
    season | round | home | away | home_goals | away_goals
    
    Note: API does not provide xG — those columns are set to NaN.
    The model gracefully falls back to goals when xG is missing.
    """
    rows = []
    for m in raw_matches:
        score = m.get("score", {})
        ft    = score.get("fullTime", {})
        hg    = ft.get("home")
        ag    = ft.get("away")
        if hg is None or ag is None:
            continue   # match has no result yet

        season_obj = m.get("season", {})
        start_year = season_obj.get("startDate", "")[:4]
        end_year   = str(int(start_year) + 1)[-2:] if start_year else "??"
        season_str = f"{start_year}-{end_year}"

        rows.append({
            "season":     season_str,
            "round":      m.get("stage", ""),
            "home":       m["homeTeam"]["name"],
            "away":       m["awayTeam"]["name"],
            "home_goals": int(hg),
            "away_goals": int(ag),
            "xg_home":    np.nan,   # not provided by free API tier
            "xg_away":    np.nan,
        })

    df = pd.DataFrame(rows)
    print(f"[Data] Parsed {len(df)} finished knockout matches across "
          f"{df['season'].nunique()} seasons")
    return df


# ══════════════════════════════════════════════════════════════════
# §2  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════

def odds_to_prob(odds_dict: dict) -> dict:
    raw   = {k: 1 / v for k, v in odds_dict.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}

def form_score(results: list, halflife: float = 3.0) -> float:
    lam = np.log(2) / halflife
    pts_map = {"W": 1.0, "D": 0.5, "L": 0.0}
    weights = [np.exp(-i * lam) for i in range(len(results))]
    pts     = [pts_map.get(r, 0.0) for r in results]
    return np.dot(pts, weights) / sum(weights)

def injury_penalty(inj: dict) -> float:
    p  = inj.get("first_choice_gk_out",  0) * 0.08
    p += inj.get("key_cb_out",            0) * 0.06
    p += inj.get("key_cm_out",            0) * 0.07
    p += inj.get("key_attacker_out",      0) * 0.09
    p += inj.get("n_starters_suspended",  0) * 0.05
    return min(p, 0.30)

def compute_team_stats(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for team in sorted(set(df["home"]) | set(df["away"])):
        hm  = df[df["home"] == team]
        aw  = df[df["away"] == team]
        gs  = list(hm["home_goals"]) + list(aw["away_goals"])
        gc  = list(hm["away_goals"]) + list(aw["home_goals"])
        xgs = list(hm["xg_home"].dropna()) + list(aw["xg_away"].dropna())
        xgc = list(hm["xg_away"].dropna()) + list(aw["xg_home"].dropna())
        n   = max(len(gs), 1)
        records.append({
            "team":                team,
            "n_games":             n,
            "avg_goals_scored":    np.mean(gs),
            "avg_goals_conceded":  np.mean(gc),
            # Fall back to goals when xG unavailable (free API tier)
            "avg_xg_scored":       np.mean(xgs) if xgs else np.mean(gs),
            "avg_xg_conceded":     np.mean(xgc) if xgc else np.mean(gc),
            "goal_diff_per_game":  (sum(gs) - sum(gc)) / n,
            "clean_sheet_rate":    np.mean([1 if g == 0 else 0 for g in gc]),
            "scoring_rate":        np.mean([1 if g > 0 else 0 for g in gs]),
        })
    return pd.DataFrame(records).set_index("team")

def build_feature_row(home: str, away: str, stats: pd.DataFrame,
                      implied_probs: dict | None = None,
                      form_scores:   dict | None = None,
                      inj_penalties: dict | None = None) -> dict:
    hs, as_ = stats.loc[home], stats.loc[away]
    return {
        "att_diff":          hs["avg_goals_scored"]   - as_["avg_goals_scored"],
        "xg_att_diff":       hs["avg_xg_scored"]      - as_["avg_xg_scored"],
        "def_diff":          as_["avg_goals_conceded"] - hs["avg_goals_conceded"],
        "xg_def_diff":       as_["avg_xg_conceded"]   - hs["avg_xg_conceded"],
        "gd_diff":           hs["goal_diff_per_game"]  - as_["goal_diff_per_game"],
        "clean_sheet_diff":  hs["clean_sheet_rate"]    - as_["clean_sheet_rate"],
        "scoring_rate_diff": hs["scoring_rate"]        - as_["scoring_rate"],
        "home_avg_scored":   hs["avg_goals_scored"],
        "away_avg_scored":   as_["avg_goals_scored"],
        "home_xg":           hs["avg_xg_scored"],
        "away_xg":           as_["avg_xg_scored"],
        "market_home_prob":  implied_probs.get(home, 0.40) if implied_probs else 0.40,
        "form_diff":  (form_scores.get(home, .5) - form_scores.get(away, .5)) if form_scores else 0.0,
        "home_form":  form_scores.get(home, .5) if form_scores else 0.5,
        "away_form":  form_scores.get(away, .5) if form_scores else 0.5,
        "injury_diff": (-(inj_penalties.get(home, 0) - inj_penalties.get(away, 0))) if inj_penalties else 0.0,
    }

def build_feature_matrix(df: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        h, a = r["home"], r["away"]
        if h not in stats.index or a not in stats.index:
            continue
        feat = build_feature_row(h, a, stats)
        feat["label"] = 1 if r["home_goals"] > r["away_goals"] else 0
        rows.append(feat)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# §3  POISSON MODEL
# ══════════════════════════════════════════════════════════════════

class PoissonModel:
    def __init__(self):
        self.teams_    = None
        self.params_   = None
        self.team_idx_ = None

    def _nll(self, params, df, n):
        ha     = params[0]
        alphas = params[1:     1 + n]
        betas  = params[1 + n: 1 + 2 * n]
        ll = 0.0
        for _, r in df.iterrows():
            hi, ai = self.team_idx_[r["home"]], self.team_idx_[r["away"]]
            lh = np.exp(alphas[hi] - betas[ai] + ha)
            la = np.exp(alphas[ai] - betas[hi])
            ll -= (poisson.logpmf(int(r["home_goals"]), lh) +
                   poisson.logpmf(int(r["away_goals"]), la))
        return ll

    def fit(self, df: pd.DataFrame):
        self.teams_    = sorted(set(df["home"]) | set(df["away"]))
        self.team_idx_ = {t: i for i, t in enumerate(self.teams_)}
        n  = len(self.teams_)
        x0 = np.zeros(1 + 2 * n); x0[0] = 0.3
        res = minimize(self._nll, x0, args=(df, n), method="L-BFGS-B",
                       options={"maxiter": 1000})
        self.params_ = res.x
        print(f"  [Poisson] Home advantage γ = {self.params_[0]:.3f}  "
              f"| Teams fitted: {n}")
        return self

    def _lambdas(self, home: str, away: str):
        n  = len(self.teams_)
        ha = self.params_[0]
        al = self.params_[1:     1 + n]
        be = self.params_[1 + n: 1 + 2 * n]
        hi, ai = self.team_idx_[home], self.team_idx_[away]
        return np.exp(al[hi] - be[ai] + ha), np.exp(al[ai] - be[hi])

    def scoreline_matrix(self, home: str, away: str, max_g: int = 8) -> np.ndarray:
        lh, la = self._lambdas(home, away)
        return np.outer(
            poisson.pmf(np.arange(max_g + 1), lh),
            poisson.pmf(np.arange(max_g + 1), la),
        )

    def simulate(self, home: str, away: str, n_sims: int = 500_000,
                 inj_penalties: dict | None = None) -> dict:
        lh, la = self._lambdas(home, away)
        if inj_penalties:
            lh *= (1 - inj_penalties.get(home, 0))
            la *= (1 - inj_penalties.get(away, 0))
        hg = np.random.poisson(lh, n_sims)
        ag = np.random.poisson(la, n_sims)
        hw90 = (hg > ag).sum()
        aw90 = (ag > hg).sum()
        dr   = (hg == ag).sum()
        return {
            "home_win_prob": (hw90 + dr // 2) / n_sims,
            "away_win_prob": (aw90 + dr - dr // 2) / n_sims,
            "draw_90_prob":  dr / n_sims,
            "lambda_home":   lh,
            "lambda_away":   la,
        }


# ══════════════════════════════════════════════════════════════════
# §4  XGBOOST MODEL
# ══════════════════════════════════════════════════════════════════

class RandomForestPredictor:
    """
    Random Forest classifier — drop-in replacement for XGBoost.
    Advantages over XGBoost for this use case:
      • Pure scikit-learn, no extra install
      • Naturally handles small datasets (bagging reduces variance)
      • Probability calibration via isotonic regression
      • SHAP TreeExplainer works natively (same API as XGBoost)
    """

    def __init__(self):
        self.model        = None
        self.scaler       = StandardScaler()
        self.feature_cols = None

    def fit(self, feat_df: pd.DataFrame):
        self.feature_cols = [c for c in feat_df.columns if c != "label"]
        X = self.scaler.fit_transform(feat_df[self.feature_cols].values)
        y = feat_df["label"].values

        base = RandomForestClassifier(
            n_estimators=500,      # more trees = more stable probabilities
            max_depth=4,           # shallow trees prevent overfitting on small dataset
            min_samples_leaf=3,    # smooths decision boundaries
            max_features="sqrt",   # sqrt(n_features) per split — standard for RF
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,             # use all CPU cores
        )
        # Isotonic calibration: corrects RF's known tendency to over-compress probs
        self.model = CalibratedClassifierCV(base, cv=3, method="isotonic")
        self.model.fit(X, y)

        cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        lls = cross_val_score(self.model, X, y, scoring="neg_log_loss",    cv=cv)
        bss = cross_val_score(self.model, X, y, scoring="neg_brier_score", cv=cv)
        print(f"  [RandomForest] CV Log-Loss: {-lls.mean():.4f} ± {lls.std():.4f}")
        print(f"  [RandomForest] CV Brier   : {-bss.mean():.4f} ± {bss.std():.4f}")
        return self

    def predict_proba_home(self, feat_row: dict) -> float:
        X = np.array([[feat_row[c] for c in self.feature_cols]])
        return self.model.predict_proba(self.scaler.transform(X))[0][1]

    def feature_importance_plot(self, feat_row: dict, home: str, away: str):
        """
        Plot feature importances using RF's built-in Mean Decrease in Impurity (MDI).
        Also annotates the actual feature values for the PSG vs Arsenal matchup.
        No external packages required — pure matplotlib.
        """
        est         = self.model.calibrated_classifiers_[0].estimator
        importances = est.feature_importances_
        indices     = np.argsort(importances)[::-1]

        feat_vals = [feat_row[c] for c in self.feature_cols]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"Random Forest Feature Analysis  ·  {home} vs {away}",
                     fontsize=13, fontweight="bold")

        # ── Left: feature importance bar chart ───────────────────
        ax1 = axes[0]
        top_n = min(12, len(self.feature_cols))
        top_idx  = indices[:top_n]
        top_imp  = importances[top_idx]
        top_feat = [self.feature_cols[i] for i in top_idx]
        colors   = ["#003f8a" if v > np.median(top_imp) else "#7fb3e8" for v in top_imp]

        ax1.barh(range(top_n), top_imp[::-1], color=colors[::-1], edgecolor="white")
        ax1.set_yticks(range(top_n))
        ax1.set_yticklabels(top_feat[::-1], fontsize=9)
        ax1.set_xlabel("Mean Decrease in Impurity (MDI)")
        ax1.set_title("Feature Importances (top 12)", fontsize=11)
        ax1.spines[["top", "right"]].set_visible(False)

        # ── Right: matchup feature values (home vs away) ─────────
        ax2 = axes[1]
        diff_feats = ["att_diff", "xg_att_diff", "def_diff", "gd_diff",
                      "form_diff", "clean_sheet_diff", "scoring_rate_diff", "injury_diff"]
        labels, home_vals, away_vals = [], [], []
        for f in diff_feats:
            if f not in self.feature_cols:
                continue
            v = feat_row[f]
            labels.append(f.replace("_diff", "").replace("_", " "))
            home_vals.append(max(v, 0))
            away_vals.append(max(-v, 0))

        y = np.arange(len(labels))
        ax2.barh(y - 0.2, home_vals, 0.4, label=home, color="#003f8a", edgecolor="white")
        ax2.barh(y + 0.2, away_vals, 0.4, label=away,  color="#EF0107", edgecolor="white")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=9)
        ax2.set_xlabel("Advantage magnitude")
        ax2.set_title("Matchup Differentials", fontsize=11)
        ax2.legend(fontsize=9)
        ax2.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        plt.savefig("ucl_feature_importance.png", dpi=150)
        plt.show()
        print("  Saved: ucl_feature_importance.png")


# ══════════════════════════════════════════════════════════════════
# §5  ENSEMBLE  (Brier-score optimised weights)
# ══════════════════════════════════════════════════════════════════

def optimise_weights(poisson_probs, xgb_probs, labels) -> tuple:
    def brier(w):
        wp, wx = w[0], 1 - w[0]
        blend  = [wp * p + wx * x for p, x in zip(poisson_probs, xgb_probs)]
        return brier_score_loss(labels, blend)
    res = minimize(brier, x0=[0.5], bounds=[(0.1, 0.9)], method="L-BFGS-B")
    wp  = float(np.clip(res.x[0], 0.1, 0.9))
    print(f"  [Ensemble] Optimal Poisson weight = {wp:.2f}  RandForest weight = {1-wp:.2f}")
    return wp, 1 - wp

def blend(poisson_home, xgb_home, w_pois=0.55, w_xgb=0.45,
          market_home=None, w_market=0.0) -> dict:
    total_w = w_pois + w_xgb + w_market
    h = (w_pois * poisson_home + w_xgb * xgb_home +
         w_market * (market_home or 0.5)) / total_w
    h = float(np.clip(h, 0.01, 0.99))
    return {
        "home_win_prob": h, "away_win_prob": 1 - h,
        "poisson_home": poisson_home, "xgb_home": xgb_home,
        "market_home":  market_home,
    }


# ══════════════════════════════════════════════════════════════════
# §6  BACKTEST  — uses API data where available
# ══════════════════════════════════════════════════════════════════

# Actual UCL Final results (ground truth for evaluation)
PAST_FINALS_TRUTH = {
    "2024-25": ("Paris Saint-Germain FC", "Inter Milan FC",          "Paris Saint-Germain FC"),
    "2023-24": ("Real Madrid CF",          "Borussia Dortmund",       "Real Madrid CF"),
    "2022-23": ("Manchester City FC",      "FC Internazionale Milano","Manchester City FC"),
    "2021-22": ("Real Madrid CF",          "Liverpool FC",            "Real Madrid CF"),
    "2020-21": ("Manchester City FC",      "Chelsea FC",              "Chelsea FC"),
    "2019-20": ("FC Bayern München",       "Paris Saint-Germain FC",  "FC Bayern München"),
    "2018-19": ("Liverpool FC",            "Tottenham Hotspur FC",    "Liverpool FC"),
    "2017-18": ("Real Madrid CF",          "Liverpool FC",            "Real Madrid CF"),
}

def run_backtest(pm: PoissonModel, xm: RandomForestPredictor,
                 stats: pd.DataFrame, df: pd.DataFrame):
    records, p_probs, x_probs, labels = [], [], [], []

    for season, (home, away, actual_winner) in PAST_FINALS_TRUTH.items():
        # Check if this final is in the API data
        in_data = ((df["home"] == home) & (df["away"] == away) &
                   (df["season"].str.startswith(season[:4]))).any()
        if not in_data:
            print(f"  [SKIP] {season} final not in dataset — add more seasons or check team names")
            continue
        if home not in pm.team_idx_ or away not in pm.team_idx_:
            print(f"  [SKIP] {season}: team not in Poisson model")
            continue

        pois = pm.simulate(home, away, n_sims=100_000)
        ph   = pois["home_win_prob"]
        xh   = xm.predict_proba_home(build_feature_row(home, away, stats)) \
               if home in stats.index and away in stats.index else 0.5

        label = 1 if actual_winner == home else 0
        p_probs.append(ph); x_probs.append(xh); labels.append(label)

        ens  = blend(ph, xh)
        pred = home if ens["home_win_prob"] > 0.5 else away
        records.append({
            "season": season, "home": home, "away": away,
            "poisson_h": round(ph, 3), "xgb_h": round(xh, 3),
            "ensemble_h": round(ens["home_win_prob"], 3),
            "predicted":  pred,
            "actual":     actual_winner,
            "correct":    pred == actual_winner,
        })

    bt = pd.DataFrame(records)
    if not bt.empty:
        acc = bt["correct"].mean()
        bs  = brier_score_loss(labels, [r["ensemble_h"] for r in records])
        print(f"\n  Accuracy : {acc:.0%}  ({bt['correct'].sum()}/{len(bt)})")
        print(f"  Brier    : {bs:.4f}")
    else:
        print("  [WARN] No backtest results — check team name mapping below")

    wp, wx = optimise_weights(p_probs, x_probs, labels) if len(labels) >= 3 else (0.55, 0.45)
    return bt, wp, wx


# ══════════════════════════════════════════════════════════════════
# §7  TEAM NAME MAPPER
# ══════════════════════════════════════════════════════════════════

# football-data.org uses full official names.  Map them to short display names.
DISPLAY_NAMES = {
    "Paris Saint-Germain FC":          "PSG",
    "Arsenal FC":                      "Arsenal",
    "Real Madrid CF":                  "Real Madrid",
    "Manchester City FC":              "Man City",
    "FC Bayern München":               "Bayern Munich",
    "Liverpool FC":                    "Liverpool",
    "Chelsea FC":                      "Chelsea",
    "FC Internazionale Milano":        "Inter Milan",
    "Inter Milan FC":                  "Inter Milan",
    "Borussia Dortmund":               "Dortmund",
    "Tottenham Hotspur FC":            "Spurs",
    "FC Barcelona":                    "Barcelona",
    "Club Atlético de Madrid":         "Atletico Madrid",
    "Juventus FC":                     "Juventus",
    "Ajax Amsterdam":                  "Ajax",
    "AS Monaco FC":                    "Monaco",
    "AS Roma":                         "Roma",
    "Olympique Lyonnais":              "Lyon",
    "RB Leipzig":                      "Leipzig",
    "Villarreal CF":                   "Villarreal",
}

def dn(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


# ══════════════════════════════════════════════════════════════════
# §8  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════

PSG_BLUE = "#003f8a"
ARS_RED  = "#EF0107"

def plot_scoreline_heatmap(pm: PoissonModel, home: str, away: str):
    mat = pm.scoreline_matrix(home, away, max_g=6)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(mat * 100, annot=True, fmt=".1f", cmap="YlOrRd",
                xticklabels=range(7), yticklabels=range(7), ax=ax,
                cbar_kws={"label": "Probability (%)"})
    ax.set_xlabel(f"{dn(away)} Goals", fontsize=12)
    ax.set_ylabel(f"{dn(home)} Goals", fontsize=12)
    ax.set_title(f"UCL Final — Scoreline Probability Matrix\n{dn(home)} vs {dn(away)}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("ucl_scoreline_heatmap.png", dpi=150); plt.show()
    print("  Saved: ucl_scoreline_heatmap.png")


def plot_dashboard(result: dict, home: str, away: str,
                   form_scores: dict, inj_pens: dict,
                   backtest_df: pd.DataFrame):
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f"UCL Final 2025-26  ·  {dn(home)} vs {dn(away)}  ·  May 30 2026  "
                 f"[Data: football-data.org]",
                 fontsize=14, fontweight="bold", y=0.98)
    import matplotlib.gridspec as gridspec
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    colors = [PSG_BLUE, ARS_RED]

    ax1 = fig.add_subplot(gs[0, 0])
    probs = [result["home_win_prob"]*100, result["away_win_prob"]*100]
    bars  = ax1.bar([dn(home), dn(away)], probs, color=colors, width=0.5, edgecolor="white", lw=1.5)
    for b, p in zip(bars, probs):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{p:.1f}%", ha="center", fontsize=13, fontweight="bold")
    ax1.set_ylim(0,100); ax1.set_title("Ensemble Win Probability", fontsize=11)
    ax1.set_ylabel("%"); ax1.spines[["top","right"]].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    model_names = ["Poisson","Rand Forest","Market"]
    h_vals = [result["poisson_home"]*100, result["xgb_home"]*100,
              (result.get("market_home") or 0.5)*100]
    a_vals = [100-v for v in h_vals]
    x = np.arange(3); w = 0.32
    ax2.bar(x-w/2, h_vals, w, label=dn(home), color=PSG_BLUE, edgecolor="white")
    ax2.bar(x+w/2, a_vals, w, label=dn(away),  color=ARS_RED,  edgecolor="white")
    ax2.set_xticks(x); ax2.set_xticklabels(model_names)
    ax2.set_ylim(0,100); ax2.set_title("Per-Model Breakdown", fontsize=11)
    ax2.set_ylabel("%"); ax2.legend(fontsize=8)
    ax2.spines[["top","right"]].set_visible(False)

    ax3 = fig.add_subplot(gs[0, 2])
    f_vals = [form_scores.get(home,.5)*100, form_scores.get(away,.5)*100]
    bars3  = ax3.bar([dn(home), dn(away)], f_vals, color=colors, width=0.5, edgecolor="white", lw=1.5)
    for b, v in zip(bars3, f_vals):
        ax3.text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{v:.0f}", ha="center", fontsize=12, fontweight="bold")
    ax3.set_ylim(0,100); ax3.set_title("Weighted Form Score (0-100)", fontsize=11)
    ax3.set_ylabel("Score"); ax3.spines[["top","right"]].set_visible(False)

    ax4 = fig.add_subplot(gs[1, 0])
    i_vals = [inj_pens.get(home,0)*100, inj_pens.get(away,0)*100]
    bars4  = ax4.bar([dn(home), dn(away)], i_vals, color=["#555","#999"], width=0.5, edgecolor="white", lw=1.5)
    for b, v in zip(bars4, i_vals):
        ax4.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{v:.0f}%", ha="center", fontsize=12, fontweight="bold")
    ax4.set_ylim(0,35); ax4.set_title("Injury Penalty (%)", fontsize=11)
    ax4.set_ylabel("%"); ax4.spines[["top","right"]].set_visible(False)

    ax5 = fig.add_subplot(gs[1, 1])
    if not backtest_df.empty:
        seasons = backtest_df["season"].tolist()
        correct = backtest_df["correct"].astype(int).tolist()
        clrs5   = ["#2ecc71" if c else "#e74c3c" for c in correct]
        ax5.bar(range(len(seasons)), correct, color=clrs5, edgecolor="white")
        ax5.set_xticks(range(len(seasons)))
        ax5.set_xticklabels(seasons, rotation=45, ha="right", fontsize=7)
        ax5.set_yticks([0,1]); ax5.set_yticklabels(["Wrong","Correct"])
        ax5.set_title(f"Backtest Accuracy: {np.mean(correct):.0%}  ({sum(correct)}/{len(correct)})", fontsize=11)
    ax5.spines[["top","right"]].set_visible(False)

    ax6 = fig.add_subplot(gs[1, 2])
    xg_h = result.get("lambda_home", 1.5)
    xg_a = result.get("lambda_away", 1.0)
    ax6.barh([dn(home), dn(away)], [xg_h, xg_a], color=[PSG_BLUE, ARS_RED], edgecolor="white", lw=1.5)
    for i, v in enumerate([xg_h, xg_a]):
        ax6.text(v+0.03, i, f"{v:.2f}", va="center", fontsize=12, fontweight="bold")
    ax6.set_xlim(0, max(xg_h, xg_a)*1.4)
    ax6.set_title("Poisson Expected Goals (90 min)", fontsize=11)
    ax6.set_xlabel("Expected Goals"); ax6.spines[["top","right"]].set_visible(False)

    plt.savefig("ucl_dashboard.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved: ucl_dashboard.png")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    SEP = "═" * 60
    print(SEP)
    print("  UCL FINAL 2025-26  ·  PREDICTION MODEL  v5")
    print("  Data: football-data.org  |  Classifier: Random Forest (sklearn only)")
    print(SEP)

    if API_TOKEN == "YOUR_API_TOKEN_HERE":
        print("\n[ERROR] Please set your API_TOKEN at the top of the script.")
        print("  Register free at: https://www.football-data.org/client/register\n")
        raise SystemExit(1)

    # §1 Fetch data from football-data.org
    raw     = fetch_all_seasons(SEASONS, use_cache=True)
    df      = parse_api_matches(raw)

    if df.empty:
        raise SystemExit("[ERROR] No match data retrieved. Check your API_TOKEN and internet connection.")

    # §2 Features
    stats   = compute_team_stats(df)
    feat_df = build_feature_matrix(df, stats)
    print(f"  Feature matrix: {feat_df.shape[0]} samples × {feat_df.shape[1]-1} features\n")

    # Verify both finalist teams are in the data
    for team in [HOME_TEAM, AWAY_TEAM]:
        if team not in stats.index:
            print(f"\n[WARN] '{team}' not found in dataset.")
            print("  Available team names (sample):")
            for t in sorted(stats.index)[:20]:
                print(f"    '{t}'")
            print("  → Update HOME_TEAM / AWAY_TEAM at the top to match exactly.")
            raise SystemExit(1)

    # §3 Poisson
    print("[§3] Fitting Poisson model…")
    pm = PoissonModel().fit(df)

    # §4 Random Forest
    print("\n[§4] Training Random Forest…")
    xm = RandomForestPredictor().fit(feat_df)

    # §6 Backtest + optimise weights
    print("\n[§6] Backtest on past UCL Finals…")
    bt_df, W_POIS, W_XGB = run_backtest(pm, xm, stats, df)
    if not bt_df.empty:
        print("\n" + bt_df[["season","predicted","actual","correct","ensemble_h"]].to_string(index=False))

    # Pre-match inputs
    implied = odds_to_prob(ODDS)
    fs = {t: form_score(FORM[t], FORM_HALFLIFE) for t in [HOME_TEAM, AWAY_TEAM]}
    ip = {t: injury_penalty(INJURIES[t]) for t in [HOME_TEAM, AWAY_TEAM]}

    print(f"\n[Inputs] Market: {dn(HOME_TEAM)} {implied[HOME_TEAM]:.1%}  {dn(AWAY_TEAM)} {implied[AWAY_TEAM]:.1%}")
    print(f"[Inputs] Form  : {dn(HOME_TEAM)} {fs[HOME_TEAM]:.2f}  {dn(AWAY_TEAM)} {fs[AWAY_TEAM]:.2f}")
    print(f"[Inputs] Injury: {dn(HOME_TEAM)} -{ip[HOME_TEAM]:.0%}  {dn(AWAY_TEAM)} -{ip[AWAY_TEAM]:.0%}")

    # §5 Final prediction
    print(f"\n[§5] FINAL PREDICTION: {dn(HOME_TEAM)} vs {dn(AWAY_TEAM)}")
    print("-" * 45)

    pois_res = pm.simulate(HOME_TEAM, AWAY_TEAM, n_sims=500_000, inj_penalties=ip)
    print(f"  Poisson  → {dn(HOME_TEAM)} {pois_res['home_win_prob']:.1%}  "
          f"{dn(AWAY_TEAM)} {pois_res['away_win_prob']:.1%}  "
          f"(draw 90': {pois_res['draw_90_prob']:.1%})")

    feat_final = build_feature_row(HOME_TEAM, AWAY_TEAM, stats,
                                   implied_probs=implied, form_scores=fs, inj_penalties=ip)
    xgb_h = xm.predict_proba_home(feat_final)
    print(f"  RandForest→ {dn(HOME_TEAM)} {xgb_h:.1%}  {dn(AWAY_TEAM)} {1-xgb_h:.1%}")

    result = blend(pois_res["home_win_prob"], xgb_h,
                   w_pois=W_POIS, w_xgb=W_XGB,
                   market_home=implied[HOME_TEAM], w_market=0.15)
    result["lambda_home"] = pois_res["lambda_home"]
    result["lambda_away"] = pois_res["lambda_away"]

    print(f"\n  {'─'*43}")
    print(f"  ENSEMBLE → {dn(HOME_TEAM)} {result['home_win_prob']:.1%}  "
          f"{dn(AWAY_TEAM)} {result['away_win_prob']:.1%}")
    winner = HOME_TEAM if result["home_win_prob"] > result["away_win_prob"] else AWAY_TEAM
    margin = abs(result["home_win_prob"] - result["away_win_prob"])
    conf   = "high" if margin > 0.10 else ("moderate" if margin > 0.05 else "low")
    print(f"  🏆 PREDICTED WINNER : {dn(winner)}  (confidence: {conf})")
    print(f"  {'─'*43}\n")

    # §7 Plots
    print("[§7] Generating plots…")
    plot_scoreline_heatmap(pm, HOME_TEAM, AWAY_TEAM)
    plot_dashboard(result, HOME_TEAM, AWAY_TEAM, fs, ip, bt_df)
    print("\n[Feature Importance] Generating RF importance plot…")
    xm.feature_importance_plot(feat_final, dn(HOME_TEAM), dn(AWAY_TEAM))

    print("\nDone. Output files:")
    print("  ucl_scoreline_heatmap.png")
    print("  ucl_dashboard.png")
    print("  ucl_feature_importance.png")
    print(f"  {CACHE_FILE}  (delete to force API re-fetch)")
