import streamlit as st
from engine import predict_match

st.set_page_config(
    page_title="Shenky Matchlab",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ SHENKY MATCHLAB")
st.caption("DATA DOESN'T GUESS. IT ANALYSES.")

st.divider()

st.subheader("AI Match Predictor")

home = st.text_input("Home Team", "Arsenal")
away = st.text_input("Away Team", "Chelsea")

st.subheader("Expected Goals")

home_xg = st.number_input(
    "Home expected goals",
    0.1, 5.0, 1.8
)

away_xg = st.number_input(
    "Away expected goals",
    0.1, 5.0, 1.2
)

if st.button("ANALYSE MATCH"):

    predictions = predict_match(home_xg, away_xg)

    st.subheader(f"{home} vs {away}")

    for market, probability in predictions.items():

        st.write(
            f"**{market}:** {probability}%"
        )
        st.progress(probability / 100)

st.divider()

st.caption("SHENKY MATCHLAB v1.0")
st.caption("Football Intelligence System")
