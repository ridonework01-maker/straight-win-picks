"""Walk-forward backtest: straight home (1) or away (2) picks in close, big-odds games."""
import io, os, time, urllib.request
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_ODDS, MAX_ODDS, MAX_GAP = 2.20, 3.50, 0.80
MAIN = "E0 E1 E2 E3 EC SC0 SC1 SC2 SC3 D1 D2 I1 I2 SP1 SP2 F1 F2 N1 B1 P1 T1 G1".split()
EXTRA = "ARG AUT BRA CHN DNK FIN IRL JPN MEX NOR POL ROU RUS SWE SWZ USA".split()
SEASONS = "1920 2021 2122 2223 2324 2425 2526 2627".split()
BASE = "https://www.football-data.co.uk"
CRITERIA = ["elo", "venue_form", "venue_goals", "shots", "rest", "h2h", "season_ppg"]


def fetch(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=60).read()
            text = raw.decode("utf-8-sig", errors="replace")
            return pd.read_csv(io.StringIO(text), on_bad_lines="skip")
        except Exception as e:
            error = e
            time.sleep(2 * attempt + 1)
    print(f"SKIPPED {url}: {error}")
    return None


def tidy(df, names, country, season, league):
    """Rename to one common set of columns; missing columns become NaN."""
    out = pd.DataFrame(index=df.index)
    for new, options in names.items():
        col = pd.Series(np.nan, index=df.index, dtype=object)
        for old in options:
            if old in df:
                col = col.fillna(df[old])
        out[new] = col
    out["country"], out["league"] = country, league
    out["season"] = out["season"] if season is None else season
    return out


def load():
    main_names = {"date": ["Date"], "home": ["HomeTeam"], "away": ["AwayTeam"],
                  "hg": ["FTHG"], "ag": ["FTAG"], "hst": ["HST"], "ast": ["AST"],
                  "oh": ["AvgH", "B365H"], "od": ["AvgD", "B365D"], "oa": ["AvgA", "B365A"],
                  "season": []}
    extra_names = {"date": ["Date"], "home": ["Home"], "away": ["Away"],
                   "hg": ["HG"], "ag": ["AG"], "hst": [], "ast": [],
                   "oh": ["AvgCH", "PSCH"], "od": ["AvgCD", "PSCD"], "oa": ["AvgCA", "PSCA"],
                   "season": ["Season"]}
    frames = []
    for season in SEASONS:
        for div in MAIN:
            df = fetch(f"{BASE}/mmz4281/{season}/{div}.csv")
            if df is not None:
                country = "SC" if div.startswith("SC") else div.rstrip("0123456789C")
                country = "E" if div == "EC" else country
                frames.append(tidy(df, main_names, country, season, div).assign(source="main"))
    for code in EXTRA:
        df = fetch(f"{BASE}/new/{code}.csv")
        if df is not None:
            frames.append(tidy(df, extra_names, code, None, code).assign(source="extra"))
    if not frames:
        raise SystemExit("No data downloaded.")
    return clean(pd.concat(frames, ignore_index=True))


def clean(df):
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")
    for c in ["hg", "ag", "hst", "ast", "oh", "od", "oa"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "home", "away", "hg", "ag"])
    df = df[df["date"] >= "2019-07-01"]
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def mean(rows, i):
    values = [r[i] for r in rows if not np.isnan(r[i])]
    return float(np.mean(values)) if values else np.nan


def build(df):
    """Every feature uses only matches played before the one being described."""
    elo = defaultdict(lambda: 1500.0)
    home_hist = defaultdict(lambda: deque(maxlen=8))  # (points, goal diff, shot diff)
    away_hist = defaultdict(lambda: deque(maxlen=8))
    season_pts = defaultdict(list)
    last_date, meetings = {}, defaultdict(lambda: deque(maxlen=5))
    rows = []
    for m in df.itertuples():
        h, a = (m.country, m.home), (m.country, m.away)
        hs, as_ = (m.season, h), (m.season, a)
        hh, ah = home_hist[h], away_hist[a]
        odds_ok = m.oh > 1 and m.od > 1 and m.oa > 1
        if odds_ok and len(hh) >= 4 and len(ah) >= 4:
            past = meetings[frozenset([h, a])]
            h2h = np.mean([p if team == h else -p for team, p in past]) if past else 0.0
            shots = mean(hh, 2) - mean(ah, 2)
            rest = 0.0
            if h in last_date and a in last_date:
                rest = min((m.date - last_date[h]).days, 14) - min((m.date - last_date[a]).days, 14)
            ppg = 0.0
            if len(season_pts[hs]) >= 3 and len(season_pts[as_]) >= 3:
                ppg = np.mean(season_pts[hs]) - np.mean(season_pts[as_])
            total = 1 / m.oh + 1 / m.od + 1 / m.oa
            rows.append(dict(
                date=m.date, league=m.league, source=m.source, home=m.home, away=m.away,
                oh=m.oh, oa=m.oa, ph=(1 / m.oh) / total, pa=(1 / m.oa) / total,
                home_won=int(m.hg > m.ag), away_won=int(m.ag > m.hg),
                elo=(elo[h] - elo[a]) / 100, venue_form=mean(hh, 0) - mean(ah, 0),
                venue_goals=mean(hh, 1) - mean(ah, 1),
                shots=0.0 if np.isnan(shots) else shots, rest=rest, h2h=h2h, season_ppg=ppg))

        # update the history AFTER the features are recorded
        gd = m.hg - m.ag
        hp, ap = (3, 0) if gd > 0 else (0, 3) if gd < 0 else (1, 1)
        expected = 1 / (1 + 10 ** ((elo[a] - elo[h] - 60) / 400))
        change = 20 * ((1 if gd > 0 else 0 if gd < 0 else 0.5) - expected)
        elo[h] += change
        elo[a] -= change
        hh.append((hp, gd, m.hst - m.ast))
        ah.append((ap, -gd, m.ast - m.hst))
        season_pts[hs].append(hp)
        season_pts[as_].append(ap)
        meetings[frozenset([h, a])].append((h, int(np.sign(gd))))
        last_date[h] = last_date[a] = m.date
    return pd.DataFrame(rows)


def predict(data, side, features):
    """Train on the past, test on the next July-June year, then roll forward."""
    price = "ph" if side == "home" else "pa"
    x = data[features].copy()
    x["market"] = np.log(data[price] / (1 - data[price]))
    y = data[f"{side}_won"]
    prob = pd.Series(np.nan, index=data.index)
    for year in range(2022, data["date"].max().year + 1):
        start, end = pd.Timestamp(year, 7, 1), pd.Timestamp(year + 1, 7, 1)
        train, test = data["date"] < start, (data["date"] >= start) & (data["date"] < end)
        if train.sum() < 2000 or test.sum() == 0:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        model.fit(x[train], y[train])
        prob[test] = model.predict_proba(x[test])[:, 1]
    return prob


def close_games(data, side):
    odds = data["oh" if side == "home" else "oa"]
    return (odds.between(MIN_ODDS, MAX_ODDS)
            & ((data["oh"] - data["oa"]).abs() <= MAX_GAP)
            & (data["date"] >= "2022-07-01"))


def score(data, side, chosen):
    """Profit per 100 staked. A draw is a lost pick."""
    picks = data[chosen]
    n = len(picks)
    if n < 2:
        return f"| {n} | - | - | - |"
    odds = picks["oh" if side == "home" else "oa"]
    profit = np.where(picks[f"{side}_won"] == 1, odds - 1, -1) * 100
    margin = 1.96 * profit.std(ddof=1) / np.sqrt(n)
    return (f"| {n} | {picks[f'{side}_won'].mean():.1%} | {odds.mean():.2f} "
            f"| {profit.mean():+.1f} (±{margin:.1f}) |")


def report(data):
    head = "| Test | Picks | Won | Avg odds | Profit per 100 |\n|---|---|---|---|---|"
    out = ["# Straight win backtest", f"Matches used: {len(data):,}. "
           f"Latest: {data['date'].max():%d %b %Y}.", ""]
    for source, label in [("main", "Main leagues (pre-match odds)"),
                          ("extra", "Extra leagues (closing odds)")]:
        part = data[data["source"] == source].reset_index(drop=True)
        if part.empty:
            out.append(f"## {label}: NO DATA")
            continue
        for side in ["home", "away"]:
            odds = part["oh" if side == "home" else "oa"]
            close = close_games(part, side)
            out += [f"## {label}: {side.upper()}", head,
                    "| Bet every close game " + score(part, side, close)]
            prob = predict(part, side, CRITERIA)
            for edge in [0.0, 0.03, 0.06]:
                chosen = close & (prob * odds - 1 > edge)
                out.append(f"| All criteria, edge above {edge:.0%} " + score(part, side, chosen))
            for name in CRITERIA:
                prob = predict(part, side, [name])
                out.append(f"| Only {name}, edge above 3% "
                           + score(part, side, close & (prob * odds - 1 > 0.03)))
            out.append("")
    out += ["**Pass mark:** at least 200 picks, and profit minus the ± figure is above zero. "
            "With this many rows, one can pass by luck, so confirm it on new matches."]
    return "\n".join(out)


if __name__ == "__main__":
    text = report(build(load()))
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
