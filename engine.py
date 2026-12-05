import math
import pandas as pd
# ==========================================
# SHENKY MATCHLAB V2
# ADVANCED FOOTBALL PREDICTION ENGINE
# ==========================================
def poisson_probability(goals, expected):
    if expected < 0:
        return 0.0
    if expected == 0:
        return 1.0 if goals == 0 else 0.0
    return (
        math.exp(-expected)
        * expected ** goals
        / math.factorial(goals)
    )
# ==========================================
# PREPARE HISTORICAL DATA
# ==========================================
def prepare_data(matches):
    required = [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals"
    ]
    if not all(c in matches.columns for c in required):
        raise ValueError("Historical data is incomplete.")
    df = matches.copy()
    df["home_goals"] = pd.to_numeric(
        df["home_goals"], errors="coerce"
    )
    df["away_goals"] = pd.to_numeric(
        df["away_goals"], errors="coerce"
    )
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce", utc=True
    )
    df = df.dropna(
        subset=required
    )
    df = df[
        (df["home_goals"] >= 0)
        & (df["away_goals"] >= 0)
    ]
    return df.sort_values(
        "date",
        ascending=False
    ).reset_index(drop=True)
# ==========================================
# TEAM MATCH HISTORY
# ==========================================
def _team_sample(matches, team, venue, n=10):
    if venue == "HOME":
        rows = matches[
            matches["home_team"] == team
        ].copy()
        rows["gf"] = rows["home_goals"]
        rows["ga"] = rows["away_goals"]
    elif venue == "AWAY":
        rows = matches[
            matches["away_team"] == team
        ].copy()
        rows["gf"] = rows["away_goals"]
        rows["ga"] = rows["home_goals"]
    else:
        home = matches[
            matches["home_team"] == team
        ][["date", "home_goals", "away_goals"]].copy()
        home.columns = ["date", "gf", "ga"]
        away = matches[
            matches["away_team"] == team
        ][["date", "away_goals", "home_goals"]].copy()
        away.columns = ["date", "gf", "ga"]
        rows = pd.concat(
            [home, away],
            ignore_index=True
        )
    rows = rows.dropna(
        subset=["gf", "ga"]
    ).sort_values(
        "date",
        ascending=False
    )
    return rows.head(n).reset_index(drop=True)
# ==========================================
# RECENT FORM WEIGHTING
# ==========================================
def weighted_mean(sample, column):
    if sample.empty:
        return None
    values = sample[column].astype(float).tolist()
    weights = [
        math.exp(-0.115 * i)
        for i in range(len(values))
    ]
    numerator = sum(
        v * w for v, w in zip(values, weights)
    )
    denominator = sum(weights)
    return numerator / denominator
# ==========================================
# SHRINK SMALL SAMPLES
# ==========================================
def _shrunk_mean(
    sample,
    column,
    league_mean,
    prior_matches=4
):
    if len(sample) == 0:
        return float(league_mean)
    observed = weighted_mean(
        sample,
        column
    )
    weights = [
        math.exp(-0.115 * i)
        for i in range(len(sample))
    ]
    total_weight = sum(weights)
    return (
        observed * total_weight
        + league_mean * prior_matches
    ) / (
        total_weight + prior_matches
    )
# ==========================================
# TEAM FORM
# ==========================================
def team_form(matches, team, n=5):
    sample = _team_sample(
        matches,
        team,
        "ALL",
        n
    )
    if sample.empty:
        return None
    wins = int(sum(
        sample["gf"] > sample["ga"]
    ))
    draws = int(sum(
        sample["gf"] == sample["ga"]
    ))
    losses = int(sum(
        sample["gf"] < sample["ga"]
    ))
    points = wins * 3 + draws
    return {
        "played": len(sample),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "goals_for": int(sample["gf"].sum()),
        "goals_against": int(sample["ga"].sum()),
        "points": points,
        "points_per_game": round(
            points / len(sample), 2
        )
    }
# ==========================================
# MAIN PREDICTION ENGINE
# ==========================================
def predict_from_history(
    matches,
    home_team,
    away_team
):
    played = prepare_data(matches)
    if played.empty:
        raise ValueError("No completed matches available.")
    if home_team == away_team:
        raise ValueError("Teams must be different.")
    teams = set(
        played["home_team"]
    ) | set(
        played["away_team"]
    )
    if home_team not in teams or away_team not in teams:
        raise ValueError("Team not found in historical data.")
    # LEAGUE AVERAGES
    league_home = float(
        played["home_goals"].mean()
    )
    league_away = float(
        played["away_goals"].mean()
    )
    if league_home <= 0 or league_away <= 0:
        raise ValueError("Insufficient goal data.")
    # HOME TEAM: HOME PERFORMANCE
    h_att = _team_sample(
        played, home_team, "HOME", 10
    )
    h_def = _team_sample(
        played, home_team, "HOME", 10
    )
    # AWAY TEAM: AWAY PERFORMANCE
    a_att = _team_sample(
        played, away_team, "AWAY", 10
    )
    a_def = _team_sample(
        played, away_team, "AWAY", 10
    )
    # FALLBACK FOR SMALL SAMPLES
    if len(h_att) < 3:
        h_att = _team_sample(
            played, home_team, "ALL", 10
        )
    if len(h_def) < 3:
        h_def = _team_sample(
            played, home_team, "ALL", 10
        )
    if len(a_att) < 3:
        a_att = _team_sample(
            played, away_team, "ALL", 10
        )
    if len(a_def) < 3:
        a_def = _team_sample(
            played, away_team, "ALL", 10
        )
    # ATTACK AND DEFENCE RATINGS
    home_scored = _shrunk_mean(
        h_att, "gf", league_home
    )
    home_conceded = _shrunk_mean(
        h_def, "ga", league_away
    )
    away_scored = _shrunk_mean(
        a_att, "gf", league_away
    )
    away_conceded = _shrunk_mean(
        a_def, "ga", league_home
    )
    # ATTACKING STRENGTH
    home_attack = home_scored / league_home
    away_attack = away_scored / league_away
    # DEFENSIVE WEAKNESS
    home_defence = home_conceded / league_away
    away_defence = away_conceded / league_home
    # EXPECTED GOALS
    home_xg = (
        league_home
        * home_attack
        * away_defence
    )
    away_xg = (
        league_away
        * away_attack
        * home_defence
    )
    home_xg = max(
        0.10, min(4.5, home_xg)
    )
    away_xg = max(
        0.10, min(4.5, away_xg)
    )
    # ======================================
    # SCORE PROBABILITY MATRIX
    # ======================================
    score_probs = {}
    for h in range(11):
        for a in range(11):
            probability = (
                poisson_probability(h, home_xg)
                * poisson_probability(a, away_xg)
            )
            score_probs[(h, a)] = probability
    total = sum(score_probs.values())
    if total <= 0:
        raise ValueError("Prediction calculation failed.")
    score_probs = {
        k: v / total
        for k, v in score_probs.items()
    }
    # ======================================
    # MATCH OUTCOME PROBABILITIES
    # ======================================
    home_win = sum(
        p for (h, a), p in score_probs.items()
        if h > a
    )
    draw = sum(
        p for (h, a), p in score_probs.items()
        if h == a
    )
    away_win = sum(
        p for (h, a), p in score_probs.items()
        if h < a
    )
    # ======================================
    # GOALS MARKETS
    # ======================================
    over15 = sum(
        p for (h, a), p in score_probs.items()
        if h + a >= 2
    )
    over25 = sum(
        p for (h, a), p in score_probs.items()
        if h + a >= 3
    )
    over35 = sum(
        p for (h, a), p in score_probs.items()
        if h + a >= 4
    )
    btts = sum(
        p for (h, a), p in score_probs.items()
        if h > 0 and a > 0
    )
    home_2plus = sum(
        p for (h, a), p in score_probs.items()
        if h >= 2
    )
    away_2plus = sum(
        p for (h, a), p in score_probs.items()
        if a >= 2
    )
    # ======================================
    # MOST LIKELY SCORE
    # ======================================
    best_score = max(
        score_probs,
        key=score_probs.get
    )
    # ======================================
    # DATA COVERAGE
    # ======================================
    coverage = min(
        100,
        round(
            (
                min(len(h_att), 10)
                + min(len(h_def), 10)
                + min(len(a_att), 10)
                + min(len(a_def), 10)
            ) / 40 * 100
        )
    )
    # ======================================
    # FINAL OUTPUT
    # ======================================
    return {
        "home_xg": round(home_xg, 2),
        "away_xg": round(away_xg, 2),
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
        "over_15": over15,
        "over_25": over25,
        "over_35": over35,
        "btts": btts,
        "home_2plus": home_2plus,
        "away_2plus": away_2plus,
        "most_likely_score": (
            f"{best_score[0]}–{best_score[1]}"
        ),
        "home_last5": team_form(
            played, home_team, 5
        ),
        "home_last10": team_form(
            played, home_team, 10
        ),
        "away_last5": team_form(
            played, away_team, 5
        ),
        "away_last10": team_form(
            played, away_team, 10
        ),
        "history_matches": len(played),
        "home_attack_strength": round(
            home_attack, 3
        ),
        "away_attack_strength": round(
            away_attack, 3
        ),
        "home_defence_strength": round(
            home_defence, 3
        ),
        "away_defence_strength": round(
            away_defence, 3
        ),
        "data_coverage": coverage
    }
