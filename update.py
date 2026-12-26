#!/usr/bin/env python3
"""Génère data.json : résultats, Elo, pronostics NHL/NBA et vérification."""
import json, os, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
from scipy.stats import norm, poisson

DATA = "data.json"
NHL = "https://api-web.nhle.com/v1"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
NOW = datetime.now(timezone.utc)
AHEAD = 3  # jours de matchs à pronostiquer
CFG = {
    "NHL": {"k": 8, "hfa": 35, "edge": 0.25, "avg": 3.05, "total": 6.5},
    "NBA": {"k": 20, "hfa": 70, "edge": 2.5, "avg": 114.0, "total": 228.5},
}
S = requests.Session()
S.headers["User-Agent"] = "pronos-gratuits/1.0"

def get(url, **params):
    for i in range(3):
        try:
            r = S.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == 2:
                raise
            time.sleep(2 * (i + 1))

def parse(d):
    return datetime.fromisoformat(d.replace("Z", "+00:00"))

def season_start():
    year = NOW.year if NOW.month >= 9 else NOW.year - 1
    return datetime(year, 10, 1, tzinfo=timezone.utc)

def fetch_nhl():
    games, day = {}, season_start()
    while day <= NOW + timedelta(days=AHEAD):
        data = get(f"{NHL}/schedule/{day:%Y-%m-%d}")
        for week in data.get("gameWeek", []):
            for g in week.get("games", []):
                if g.get("gameType") not in (2, 3):
                    continue
                h, a = g["homeTeam"], g["awayTeam"]
                name = lambda t: " ".join(filter(None, [
                    t.get("placeName", {}).get("default"),
                    t.get("commonName", {}).get("default")])) or t["abbrev"]
                state = g.get("gameState")
                games[str(g["id"])] = {
                    "id": str(g["id"]), "date": g["startTimeUTC"],
                    "home": h["abbrev"], "away": a["abbrev"],
                    "home_name": name(h), "away_name": name(a),
                    "hs": h.get("score"), "as": a.get("score"),
                    "final": state in ("FINAL", "OFF"),
                    "upcoming": state in ("FUT", "PRE") and g.get("gameScheduleState", "OK") == "OK",
                }
        day += timedelta(days=7)
    return sorted(games.values(), key=lambda g: g["date"])

def fetch_nba():
    games, day = {}, season_start()
    while day <= NOW + timedelta(days=AHEAD):
        end = day + timedelta(days=6)
        data = get(ESPN, dates=f"{day:%Y%m%d}-{end:%Y%m%d}", limit=500)
        for e in data.get("events", []):
            if e.get("season", {}).get("type") not in (2, 3, 5):
                continue
            teams = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
            h, a = teams["home"], teams["away"]
            st = e["status"]["type"]
            games[e["id"]] = {
                "id": e["id"], "date": e["date"],
                "home": h["team"]["abbreviation"], "away": a["team"]["abbreviation"],
                "home_name": h["team"]["displayName"], "away_name": a["team"]["displayName"],
                "hs": int(h.get("score") or 0), "as": int(a.get("score") or 0),
                "final": bool(st.get("completed")),
                "upcoming": st.get("name") == "STATUS_SCHEDULED",
            }
        day = end + timedelta(days=1)
    return sorted(games.values(), key=lambda g: g["date"])

def build_ratings(games, cfg):
    teams = {}
    new = lambda: {"elo": 1500.0, "pf": [], "pa": [], "form": []}
    for g in games:
        if not g["final"] or g["hs"] is None or g["hs"] == g["as"]:
            continue
        h, a = teams.setdefault(g["home"], new()), teams.setdefault(g["away"], new())
        diff = h["elo"] + cfg["hfa"] - a["elo"]
        exp = 1 / (1 + 10 ** (-diff / 400))
        res = 1.0 if g["hs"] > g["as"] else 0.0
        winner_diff = diff if res else -diff
        mov = np.log(abs(g["hs"] - g["as"]) + 1) * 2.2 / (2.2 + 0.001 * winner_diff)
        delta = cfg["k"] * mov * (res - exp)
        h["elo"] += delta
        a["elo"] -= delta
        h["form"].append(res - exp)
        a["form"].append(exp - res)
        for t, pf, pa in ((h, g["hs"], g["as"]), (a, g["as"], g["hs"])):
            t["pf"].append(pf)
            t["pa"].append(pa)
    return teams

def rate(values, avg):
    """60 % saison + 40 % 10 derniers, ramené vers la moyenne si peu de matchs."""
    if not values:
        return avg
    blend = 0.6 * np.mean(values) + 0.4 * np.mean(values[-10:])
    return float((blend * len(values) + avg * 8) / (len(values) + 8))

def predict(g, league, teams):
    cfg = CFG[league]
    empty = {"elo": 1500.0, "pf": [], "pa": [], "form": []}
    h, a = teams.get(g["home"], empty), teams.get(g["away"], empty)
    form = lambda t: 100 * float(np.mean(t["form"][-10:])) if t["form"] else 0.0
    diff = h["elo"] + form(h) + cfg["hfa"] - a["elo"] - form(a)
    p_elo = 1 / (1 + 10 ** (-diff / 400))
    avg = cfg["avg"]
    xh = (rate(h["pf"], avg) + rate(a["pa"], avg)) / 2 + cfg["edge"] / 2
    xa = (rate(a["pf"], avg) + rate(h["pa"], avg)) / 2 - cfg["edge"] / 2
    total, line = xh + xa, cfg["total"]
    if league == "NHL":
        n = np.arange(16)
        m = np.outer(poisson.pmf(n, xh), poisson.pmf(n, xa))
        m /= m.sum()
        p_pts = np.tril(m, -1).sum() + np.trace(m) * p_elo
        # Un match nul après 60 min ajoute un but (prolongation ou tirs au but)
        goals = np.add.outer(n, n) + np.eye(16)
        p_over = m[goals > line].sum()
        total += np.trace(m)
    else:
        p_pts = norm.cdf((xh - xa) / 12.5)
        p_over = norm.sf(line, loc=total, scale=18)
    p_home = float(np.clip(0.6 * p_elo + 0.4 * p_pts, 0.05, 0.95))
    return {
        "pick": "home" if p_home >= 0.5 else "away",
        "confidence": round(100 * max(p_home, 1 - p_home), 1),
        "total": round(float(total), 1), "line": line,
        "ou": "over" if p_over >= 0.5 else "under",
        "ou_confidence": round(100 * float(max(p_over, 1 - p_over)), 1),
        "expected": {"home": round(float(xh), 1), "away": round(float(xa), 1)},
    }

CACHE = {}

def team_skaters(abbr):
    if abbr not in CACHE:
        out = []
        skaters = get(f"{NHL}/club-stats/{abbr}/now").get("skaters", [])
        for p in sorted(skaters, key=lambda p: p.get("goals", 0), reverse=True)[:7]:
            info = get(f"{NHL}/player/{p['playerId']}/landing")
            last = info.get("last5Games", [])[:5]
            season = p.get("goals", 0) / max(p.get("gamesPlayed", 0), 1)
            recent = sum(x.get("goals", 0) for x in last) / len(last) if last else season
            out.append({
                "name": f"{p['firstName']['default']} {p['lastName']['default']}",
                "team": abbr, "rate": 0.6 * season + 0.4 * recent,
                "last5": sum(x.get("goals", 0) for x in last),
            })
        CACHE[abbr] = out
    return CACHE[abbr]

def scorers(g, pred):
    found = []
    for side in ("home", "away"):
        factor = pred["expected"][side] / CFG["NHL"]["avg"]
        for p in team_skaters(g[side]):
            found.append({"name": p["name"], "team": p["team"], "last5": p["last5"],
                          "prob": round(100 * float(-np.expm1(-p["rate"] * factor)), 1)})
    return sorted(found, key=lambda p: p["prob"], reverse=True)[:4]

def process(league, games, history):
    teams = build_ratings(games, CFG[league])
    by_id = {g["id"]: g for g in games}
    for key, rec in list(history.items()):
        if rec["league"] != league or rec["status"] != "pending":
            continue
        g = by_id.get(rec["id"])
        if g and g["final"] and g["hs"] != g["as"]:
            winner = "home" if g["hs"] > g["as"] else "away"
            points = g["hs"] + g["as"]
            rec.update(status="final", score={"home": g["hs"], "away": g["as"]},
                       won=rec["pick"] == winner,
                       ou_won=(points > rec["line"]) == (rec["ou"] == "over"))
        elif parse(rec["date"]) < NOW - timedelta(days=4):
            del history[key]  # reporté ou annulé
    for g in games:
        start = parse(g["date"])
        # Jamais de pronostic créé ou modifié après le coup d'envoi
        if not g["upcoming"] or not NOW < start <= NOW + timedelta(days=AHEAD):
            continue
        rec = {k: g[k] for k in ("id", "date", "home", "away", "home_name", "away_name")}
        rec.update(predict(g, league, teams), league=league, status="pending")
        if league == "NHL":
            try:
                rec["scorers"] = scorers(g, rec)
            except (requests.RequestException, KeyError, ValueError) as err:
                print(f"Buteurs indisponibles {g['id']}: {err}", file=sys.stderr)
        history[f"{league}-{g['id']}"] = rec

def stats(records):
    done = [r for r in records if r["status"] == "final"]
    pct = lambda key: round(100 * sum(r[key] for r in done) / len(done), 1) if done else None
    return {"settled": len(done), "wins": sum(r["won"] for r in done),
            "win_rate": pct("won"), "ou_rate": pct("ou_won")}

def main():
    old = {}
    if os.path.exists(DATA):
        with open(DATA, encoding="utf-8") as f:
            old = json.load(f)  # fichier corrompu : on s'arrête, sans l'écraser
    history = {f"{r['league']}-{r['id']}": r for r in old.get("games", [])}
    errors = []
    for league, fetch in (("NHL", fetch_nhl), ("NBA", fetch_nba)):
        try:
            process(league, fetch(), history)
        except Exception as err:  # une ligue en panne ne bloque pas l'autre
            errors.append(league)
            print(f"Erreur {league}: {err!r}", file=sys.stderr)
    if len(errors) == 2:
        sys.exit("Aucune source disponible : data.json conservé.")
    records = sorted(history.values(), key=lambda r: r["date"])
    output = {
        "updated": NOW.isoformat(timespec="seconds"), "errors": errors,
        "stats": {"ALL": stats(records),
                  **{l: stats([r for r in records if r["league"] == l]) for l in CFG}},
        "games": records,
    }
    with open(DATA + ".tmp", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(DATA + ".tmp", DATA)
    print(f"{len(records)} pronostics enregistrés.")

if __name__ == "__main__":
    main()