import requests
import pandas as pd

BASE_URL = "https://api.football-data.org/v4"


class FootballDataError(Exception):
    pass


def _get(path, token, params=None):

    if not token:
        raise FootballDataError(
            "API token is not configured."
        )

    try:
        response = requests.get(
            f"{BASE_URL}{path}",
            headers={"X-Auth-Token": token},
            params=params or {},
            timeout=25
        )

    except requests.RequestException as exc:
        raise FootballDataError(
            f"Network error: {exc}"
        ) from exc

    if response.status_code == 401:
        raise FootballDataError(
            "Invalid API token."
        )

    if response.status_code == 403:
        raise FootballDataError(
            "Competition access denied."
        )

    if response.status_code == 429:
        raise FootballDataError(
            "API rate limit reached. Please wait."
        )

    if not response.ok:
        raise FootballDataError(
            f"API error: {response.status_code}"
        )

    meta = {
        "remaining": response.headers.get(
            "X-Requests-Available-Minute",
            "unknown"
        )
    }

    return response.json(), meta


def get_competitions(token):

    payload, meta = _get(
        "/competitions",
        token
    )

    competitions = payload.get(
        "competitions",
        []
    )

    competitions = [
        c for c in competitions
        if c.get("code")
    ]

    competitions.sort(
        key=lambda c: c.get("name", "")
    )

    return competitions, meta


def get_competition_matches(
    token,
    code,
    date_from,
    date_to
):

    payload, meta = _get(
        f"/competitions/{code}/matches",
        token,
        params={
            "dateFrom": date_from,
            "dateTo": date_to
        }
    )

    rows = []

    for match in payload.get("matches", []):

        score = (
            match.get("score") or {}
        ).get("fullTime") or {}

        home = match.get("homeTeam") or {}
        away = match.get("awayTeam") or {}

        rows.append({

            "match_id": match.get("id"),

            "date": match.get("utcDate"),

            "status": match.get("status"),

            "competition": (
                match.get("competition") or {}
            ).get("name", code),

            "home_team": home.get("name"),

            "away_team": away.get("name"),

            "home_goals": score.get("home"),

            "away_goals": score.get("away"),

            "matchday": match.get("matchday")
        })

    return pd.DataFrame(rows), meta
