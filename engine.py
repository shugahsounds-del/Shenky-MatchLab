import math

def poisson_probability(goals, expected):
    return (math.exp(-expected) *
            expected**goals /
            math.factorial(goals))

def predict_match(home_xg, away_xg):

    results = {}

    for h in range(9):
        for a in range(9):

            p = (poisson_probability(h, home_xg) *
                 poisson_probability(a, away_xg))

            results[(h, a)] = p

    home_win = sum(
        p for (h, a), p in results.items() if h > a
    )

    draw = sum(
        p for (h, a), p in results.items() if h == a
    )

    away_win = sum(
        p for (h, a), p in results.items() if h < a
    )

    over_15 = sum(
        p for (h, a), p in results.items() if h + a >= 2
    )

    over_25 = sum(
        p for (h, a), p in results.items() if h + a >= 3
    )

    btts = sum(
        p for (h, a), p in results.items() if h > 0 and a > 0
    )

    return {
        "Home Win": round(home_win * 100, 2),
        "Draw": round(draw * 100, 2),
        "Away Win": round(away_win * 100, 2),
        "Over 1.5": round(over_15 * 100, 2),
        "Over 2.5": round(over_25 * 100, 2),
        "BTTS": round(btts * 100, 2)
    }
