import streamlit as st
import pandas as pd
from datetime import date, timedelta

from engine import predict_from_history

from api_client import (
    get_competitions,
    get_competition_matches,
    FootballDataError
)

st.set_page_config(
    page_title="Shenky MatchLab",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ SHENKY MATCHLAB")
st.caption("DATA DOESN'T GUESS. IT ANALYSES.")

st.divider()

st.subheader("AI FOOTBALL INTELLIGENCE ENGINE")

token = st.secrets.get(
    "FOOTBALL_DATA_TOKEN",
    ""
)

if not token:
    st.error("Football API token not configured.")
    st.stop()

try:
    competitions, meta = get_competitions(token)

except FootballDataError as e:
    st.error(str(e))
    st.stop()

if not competitions:
    st.warning("No competitions available.")
    st.stop()

competition_names = {
    c["name"]: c["code"]
    for c in competitions
}

selected_competition = st.selectbox(
    "SELECT COMPETITION",
    list(competition_names.keys())
)

competition_code = competition_names[
    selected_competition
]

st.divider()

st.subheader("HISTORICAL DATA")

today = date.today()

col1, col2 = st.columns(2)

with col1:
    date_from = st.date_input(
        "FROM",
        today - timedelta(days=365)
    )

with col2:
    date_to = st.date_input(
        "TO",
        today
    )

if date_from > date_to:
    st.error("Invalid date range.")
    st.stop()

if st.button("LOAD FOOTBALL DATA"):

    try:
        with st.spinner("Loading football intelligence..."):

            matches, meta = get_competition_matches(
                token,
                competition_code,
                date_from.isoformat(),
                date_to.isoformat()
            )

        if matches.empty:
            st.warning("No matches found.")
            st.stop()

        st.session_state["matches"] = matches
        st.session_state["competition"] = selected_competition

    except FootballDataError as e:
        st.error(str(e))
        st.stop()

if "matches" not in st.session_state:
    st.info("Load historical football data to begin.")
    st.stop()

matches = st.session_state["matches"]

played = matches.dropna(
    subset=["home_goals", "away_goals"]
).copy()

if played.empty:
    st.warning("No completed matches available.")
    st.stop()

st.success(
    f"{len(played)} completed matches loaded."
)

st.metric(
    "HISTORICAL MATCHES",
    len(played)
)

teams = sorted(
    set(
        played["home_team"].dropna().tolist()
        + played["away_team"].dropna().tolist()
    )
)

st.divider()

st.subheader("MATCH ANALYSIS")

col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox(
        "HOME TEAM",
        teams
    )

with col2:

    away_options = [
        team for team in teams
        if team != home_team
    ]

    away_team = st.selectbox(
        "AWAY TEAM",
        away_options
    )

if st.button("ANALYSE MATCH", type="primary"):

    try:

        with st.spinner(
            "Shenky AI is analysing match intelligence..."
        ):

            result = predict_from_history(
                played,
                home_team,
                away_team
            )

        st.divider()

        st.header(
            f"{home_team} vs {away_team}"
        )

        st.subheader("EXPECTED GOALS")

        c1, c2 = st.columns(2)

        c1.metric(
            "HOME xG",
            result["home_xg"]
        )

        c2.metric(
            "AWAY xG",
            result["away_xg"]
        )

        st.divider()

        st.subheader("MATCH PROBABILITIES")

        markets = {
            "Home Win": result["home_win"],
            "Draw": result["draw"],
            "Away Win": result["away_win"],
            "Over 1.5 Goals": result["over_15"],
            "Over 2.5 Goals": result["over_25"],
            "Over 3.5 Goals": result["over_35"],
            "Both Teams To Score": result["btts"],
            "Home 2+ Goals": result["home_2plus"],
            "Away 2+ Goals": result["away_2plus"]
        }

        market_data = []

        for market, probability in markets.items():

            percentage = round(
                probability * 100,
                2
            )

            market_data.append({
                "Market": market,
                "Probability": percentage
            })

            st.write(
                f"**{market}: {percentage}%**"
            )

            st.progress(
                min(1.0, max(0.0, probability))
            )

        st.divider()

        st.subheader("🏆 TOP 3 STATISTICAL SIGNALS")

        ranked = sorted(
            market_data,
            key=lambda x: x["Probability"],
            reverse=True
        )

        for i, pick in enumerate(ranked[:3], 1):

            st.success(
                f"#{i} {pick['Market']} — "
                f"{pick['Probability']}%"
            )

        st.caption(
            "These are probability rankings, not guaranteed outcomes. "
            "Markets from the same match may be correlated."
        )

        st.divider()

        st.subheader("MOST LIKELY SCORE")

        st.markdown(
            f"# {result['most_likely_score']}"
        )

        st.caption(
            f"Based on {result['history_matches']} "
            "historical matches."
        )

        st.divider()

        st.subheader("TEAM FORM ANALYSIS")

        form1, form2 = st.columns(2)

        with form1:

            st.markdown(f"### {home_team}")

            st.write("LAST 5 MATCHES")

            st.json(result["home_last5"])

            st.write("LAST 10 MATCHES")

            st.json(result["home_last10"])

        with form2:

            st.markdown(f"### {away_team}")

            st.write("LAST 5 MATCHES")

            st.json(result["away_last5"])

            st.write("LAST 10 MATCHES")

            st.json(result["away_last10"])

        st.divider()

        st.subheader("SHENKY MATCHLAB VERDICT")

        strongest = ranked[0]

        st.info(
            f"Strongest statistical signal: "
            f"{strongest['Market']} "
            f"({strongest['Probability']}%)."
        )

        st.caption(
            "SHENKY MATCHLAB V1.1 | "
            "FOOTBALL INTELLIGENCE SYSTEM"
        )

        st.caption(
            "Predictions are statistical estimates, "
            "not guaranteed results."
        )

    except (ValueError, KeyError) as e:

        st.error(
            f"Analysis error: {e}"
        )

st.divider()

st.caption(
    "SHENKY MATCHLAB | POWERED BY SHUGAH SOUNDS"
)
