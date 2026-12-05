import math
import pandas as pd


def poisson_probability(goals, expected):

    if expected < 0:
        return 0.0

    return (
        math.exp(-expected)
        * expected**goals
        / math.factorial(goals)
    )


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

    return rows.head(n)


def _shrunk_mean(
    sample,
    column,
    league_mean,
    prior_matches=4
):

    if len(sample) == 0:
        return float(league_mean)

    observed = float(sample[column].mean())

    return (
        observed * len(sample)
        + league_mean * prior_matches
    ) / (len(sample) + prior_matches)


def team_form(matches, team, n=5):

    sample = _team_sample(
        matches,
        team,
        "ALL",
        n=n
    )

    if sample.empty:
        return None

    points = 0

    for _, row in sample.iterrows():

        if row["gf"] > row["ga"]:
            points += 3

        elif row["gf"] == row["ga"]:
            points += 1

    return {
        "played": len(sample),
        "wins": int(sum(sample["gf"] > sample["ga"])),
        "draws": int(sum(sample["gf"] == sample["ga"])),
        "losses": int(sum(sample["gf"] < sample["ga"])),
        "goals_for": round(float(sample["gf"].sum()), 1),
        "goals_against": round(float(sample["ga"].sum()), 1),
        "points": points,
        "points_per_game": round(
            points / len(sample),
            2
        )
    }


def predict_from_history(
    matches,
    home_team,
    away_team
):

    required = {
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals"
    }

    if not required.issubset(matches.columns):
        raise ValueError("Historical data is incomplete.")

    played = matches.dropna(
        subset=["home_goals", "away_goals"]
    ).copy()

    if played.empty:
        raise ValueError("No completed matches available.")

    played["home_goals"] = pd.to_numeric(
        played["home_goals"],
        errors="coerce"
    )

    played["away_goals"] = pd.to_numeric(
        played["away_goals"],
        errors="coerce"
    )

    played = played.dropna(
        subset=["home_goals", "away_goals"]
    )

    league_home = float(
        played["home_goals"].mean()
    )

    league_away = float(
        played["away_goals"].mean()
    )

    if league_home <= 0 or league_away <= 0:
        raise ValueError("Insufficient goal data.")

    h_att = _team_sample(
        played, home_team, "HOME", 10
    )

    h_def = _team_sample(
        played, home_team, "AWAY", 10
    )

    a_att = _team_sample(
        played, away_team, "AWAY", 10
    )

    a_def = _team_sample(
        played, away_team, "HOME", 10
    )

    if len(h_att) < 2:
        h_att = _team_sample(played, home_team, "ALL", 10)

    if len(h_def) < 2:
        h_def = _team_sample(played, home_team, "ALL", 10)

    if len(a_att) < 2:
        a_att = _team_sample(played, away_team, "ALL", 10)

    if len(a_def) < 2:
        a_def = _team_sample(played, away_team, "ALL", 10)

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

    home_xg = max(
        0.15,
        min(
            4.5,
            league_home
            * (home_scored / league_home)
            * (away_conceded / league_home)
        )
    )

    away_xg = max(
        0.15,
        min(
            4.5,
            league_away
            * (away_scored / league_away)
            * (home_conceded / league_away)
        )
    )

    score_probs = {}

    for h in range(11):

        for a in range(11):

            score_probs[(h, a)] = (
                poisson_probability(h, home_xg)
                * poisson_probability(a, away_xg)
            )

    total = sum(score_probs.values())

    score_probs = {
        k: v / total
        for k, v in score_probs.items()
    }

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

    best_score = max(
        score_probs,
        key=score_probs.get
    )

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

        "home_last5": team_form(played, home_team, 5),
        "home_last10": team_form(played, home_team, 10),

        "away_last5": team_form(played, away_team, 5),
        "away_last10": team_form(played, away_team, 10),

        "history_matches": len(played)
    }
