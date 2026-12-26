"""Put Pinnacle's fair 1X2 probabilities in a sheet; type SportyBet odds beside them."""
import csv, json, os, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

API = "https://api.the-odds-api.com/v4/sports"
MAX_LEAGUES, HOURS_AHEAD = 20, 48


def get(path, **params):
    params["apiKey"] = os.environ["ODDS_API_KEY"]
    with urllib.request.urlopen(f"{API}{path}?{urllib.parse.urlencode(params)}", timeout=60) as r:
        return json.load(r)


def main():
    now = datetime.now(timezone.utc)
    leagues = [s["key"] for s in get("/")
               if s["key"].startswith("soccer_") and not s["has_outrights"]]
    matches = []
    for key in leagues[:MAX_LEAGUES]:  # each league costs 1 credit
        for game in get(f"/{key}/odds", bookmakers="pinnacle", markets="h2h"):
            start = datetime.fromisoformat(game["commence_time"].replace("Z", "+00:00"))
            if not now < start < now + timedelta(hours=HOURS_AHEAD) or not game["bookmakers"]:
                continue
            prices = {o["name"]: o["price"] for o in game["bookmakers"][0]["markets"][0]["outcomes"]}
            names = [game["home_team"], "Draw", game["away_team"]]
            if not all(n in prices for n in names):
                continue
            total = sum(1 / prices[n] for n in names)
            fair = [(1 / prices[n]) / total for n in names]
            matches.append((start, game["sport_title"], names[0], names[2], fair))

    with open("edge_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        sheet = csv.writer(f)
        sheet.writerow(["Kickoff (Nigeria)", "League", "Home", "Away",
                        "Fair home", "Fair draw", "Fair away",
                        "SportyBet 1", "SportyBet X", "SportyBet 2",
                        "Edge 1", "Edge X", "Edge 2", "Odds fetched"])
        for row, (start, league, home, away, fair) in enumerate(sorted(matches), start=2):
            edges = [f'=IF({odds}{row}="","",{p}{row}*{odds}{row}-1)'
                     for p, odds in zip("EFG", "HIJ")]
            local = lambda t: (t + timedelta(hours=1)).strftime("%d %b %H:%M")
            sheet.writerow([local(start), league, home, away, *[round(p, 4) for p in fair],
                            "", "", "", *edges, local(now)])
    print(f"{len(matches)} matches written")


if __name__ == "__main__":
    main()
