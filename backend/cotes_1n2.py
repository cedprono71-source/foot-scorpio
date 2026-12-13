"""Compare le 1N2 du modèle à celui des bookmakers (The Odds API), sur les mêmes matchs."""
import math
import os
from datetime import datetime, timezone
from difflib import SequenceMatcher

import requests
from fastapi import APIRouter, HTTPException

SPORTS = {
    "fra.1": "soccer_france_ligue_one", "fra.2": "soccer_france_ligue_two",
    "eng.1": "soccer_epl", "eng.2": "soccer_efl_champ",
    "esp.1": "soccer_spain_la_liga", "ita.1": "soccer_italy_serie_a",
    "ger.1": "soccer_germany_bundesliga", "ned.1": "soccer_netherlands_eredivisie",
    "por.1": "soccer_portugal_primeira_liga", "bel.1": "soccer_belgium_first_div",
    "uefa.champions": "soccer_uefa_champs_league", "uefa.europa": "soccer_uefa_europa_league",
}


def create_router(db, normalize_name):
    router = APIRouter()
    with db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS odds_1n2 (
                event_id TEXT PRIMARY KEY,
                p_home DOUBLE PRECISION, p_draw DOUBLE PRECISION, p_away DOUBLE PRECISION,
                books INTEGER, taken_at TEXT
            )
        """)

    def similarity(a, b):
        a, b = normalize_name(a), normalize_name(b)
        ta, tb = set(a.split()), set(b.split())
        if ta and tb and (ta <= tb or tb <= ta):
            return 0.9 if a != b else 1.0
        return SequenceMatcher(None, a, b).ratio()

    def market_probs(event):
        """Moyenne des bookmakers, marge retirée."""
        probs = []
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                prices = {o.get("name"): o.get("price") for o in market.get("outcomes", [])}
                trio = [prices.get(event["home_team"]), prices.get("Draw"), prices.get(event["away_team"])]
                if all(x and x > 1 for x in trio):
                    inverse = [1 / x for x in trio]
                    probs.append([x / sum(inverse) for x in inverse])
        if not probs:
            return None, 0
        return [sum(p[i] for p in probs) / len(probs) for i in range(3)], len(probs)

    @router.get("/api/odds/1n2/snapshot")
    def snapshot():
        """À appeler UNE fois par jour (cron). 1 crédit par championnat ayant des matchs en attente."""
        key = os.getenv("ODDS_API_KEY", "")
        if not key:
            raise HTTPException(status_code=400, detail="Variable ODDS_API_KEY absente.")
        with db() as conn:
            pending = conn.execute("""
                SELECT event_id, league_code, home_team, away_team
                FROM predictions_log WHERE outcome IS NULL
            """).fetchall()
        saved, errors, remaining = 0, [], None
        for code in sorted({r["league_code"] for r in pending} & set(SPORTS)):
            try:
                response = requests.get(
                    f"https://api.the-odds-api.com/v4/sports/{SPORTS[code]}/odds",
                    params={"apiKey": key, "regions": "eu", "markets": "h2h", "oddsFormat": "decimal"},
                    timeout=20)
                remaining = response.headers.get("x-requests-remaining", remaining)
                if not response.ok:  # ne pas renvoyer l'URL : elle contient la clé
                    errors.append(f"{code} : HTTP {response.status_code}")
                    continue
                events = response.json()
            except Exception as exc:
                errors.append(f"{code} : {type(exc).__name__}")
                continue
            now = datetime.now(timezone.utc)
            upcoming = [e for e in events
                        if datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) > now]
            for row in (r for r in pending if r["league_code"] == code):
                scored = [(min(similarity(row["home_team"], e["home_team"]),
                               similarity(row["away_team"], e["away_team"])), e) for e in upcoming]
                if not scored:
                    continue
                score, event = max(scored, key=lambda x: x[0])
                probs, books = market_probs(event)
                if score < 0.65 or not probs:
                    continue
                with db() as conn:
                    conn.execute("""
                        INSERT INTO odds_1n2 (event_id, p_home, p_draw, p_away, books, taken_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(event_id) DO UPDATE SET
                            p_home = excluded.p_home, p_draw = excluded.p_draw,
                            p_away = excluded.p_away, books = excluded.books,
                            taken_at = excluded.taken_at
                    """, (row["event_id"], *probs, books, now.isoformat()))
                saved += 1
        return {"cotes_enregistrees": saved, "erreurs": errors, "credits_restants": remaining}

    @router.get("/api/odds/1n2/report")
    def report():
        with db() as conn:
            rows = conn.execute("""
                SELECT p.p_home AS mh, p.p_draw AS md, p.p_away AS ma,
                       o.p_home AS bh, o.p_draw AS bd, o.p_away AS ba, p.outcome AS outcome
                FROM predictions_log p JOIN odds_1n2 o ON o.event_id = p.event_id
                WHERE p.outcome IS NOT NULL
            """).fetchall()
        n = len(rows)
        if not n:
            return {"matchs": 0, "message": "Aucun match réglé avec cotes pour l'instant."}

        def log_loss(columns, scale):
            return round(-sum(math.log(max(1e-12, r[columns[r["outcome"]]] / scale))
                              for r in rows) / n, 4)

        model = log_loss(("mh", "md", "ma"), 100)
        market = log_loss(("bh", "bd", "ba"), 1)
        return {"matchs": n, "log_loss_modele": model, "log_loss_bookmakers": market,
                "ecart": round(model - market, 4),
                "lecture": "Écart négatif = le modèle fait mieux. Sous 300 matchs, rester prudent."}

    return router

