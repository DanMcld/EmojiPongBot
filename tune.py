#!/usr/bin/env python3
"""Learn from saved games without playing any.

    python3 tune.py --android      (leave out --android for the iPhone's games)

It tries prediction settings against the saved
ball paths and keeps a change only if it would have caught more. It can't judge
paddle speed or lag: train.py still measures those on the phone.
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import emojipong as pong

# setting: (first change to try, lowest, highest)
PREDICTION = {"left": (1.5, -6, 6), "right": (1.5, -6, 6), "top": (2, -8, 8),
              "floor": (3, -10, 10), "spread": (0.6, 0.6, 2.5), "lead": (0.06, 0, 0.06)}
GAMES_USED = 12         # the longest games: they hold the fast, difficult bounces
EARLY = 0.12            # the aim must be right this many seconds before landing


def end_of_play(rows):
    """Older logs carry on into the game-over animation: find where play ended."""
    before = None                               # (time, height) of the last sighting
    for i, r in enumerate(rows):
        x, y = float(r["ball_x"]), float(r["ball_y"])
        if x <= 0 or r.get("new_frame") == "0" or (before and before[2] == (x, y)):
            continue
        t = float(r["time"])
        if before and t - before[0] > 0.35 and before[1] > 0.9 * float(r["floor"]) + 40 and y < before[1] - 40:
            return i
        before = (t, y, (x, y))
    return len(rows)


def read_log(path):
    """-> (rows, frame height), or None if the log is unusable."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("region") and r.get("paddle_width")]
    rows = rows[:end_of_play(rows)]
    if len(rows) < 100:
        return None
    w, h = map(int, rows[0]["region"].split("x"))
    return rows, round(h * pong.WIDTH / w)


def replay(rows, height, params=None):
    """Feed the logged ball sightings through the predictor again.
    -> (times, aims, paddle widths, [(time, x) of each landing, x None if unsure])"""
    class Replay(pong.Tracker):
        def find_ball(self, sighting, t):
            return sighting

    width = float(rows[0]["paddle_width"])
    tracker = Replay(pong.WIDTH, height, (pong.WIDTH / 2 - width / 2, height * 0.9, width, 38), params)
    landings, previous = pong.Landings(), None
    times, aims, widths, contacts = [], [], [], []
    for row in rows:
        t, ball = float(row["time"]), (float(row["ball_x"]), float(row["ball_y"]))
        tracker.resize_paddle(float(row["paddle_width"]))
        new = ball[0] > 0 and ball != previous
        previous = ball
        aims.append(tracker.update((*ball, float(row["radius"]) or 23) if new else None, t))
        times.append(t)
        widths.append(tracker.pw)
        landings.update(t, tracker, tracker.target)
        if len(landings.contacts) > len(contacts):
            contacts.append((t, landings.contacts[-1]))
    landings.missed(tracker)
    if len(landings.contacts) > len(contacts):
        contacts.append((times[-1], landings.contacts[-1]))
    return np.array(times), np.array(aims), np.array(widths), contacts


def saved_logs():
    return sorted(pong.RUNS.glob("**/log.csv"), key=lambda p: p.stat().st_mtime)


def set_up(runs, geometry):             # each worker process needs the same setup
    pong.RUNS = runs
    pong.GEOMETRY.update(geometry)


def score_game(job):
    """-> (landings the paddle would have missed, total distance off), fast ones count double."""
    (rows, height), truth, params = job
    times, aims, widths, _ = replay(rows, height, params)
    missed, off = 0, 0.0
    for when, x in truth:
        i = max(int(np.searchsorted(times, when - EARLY)) - 1, 0)
        away = abs(aims[i] - x)
        weight = 2 if when > 60 else 1
        missed += weight * (away > widths[i] / 2 + 15)
        off += weight * min(away, 100)
    return missed, off


def main():
    geometry = {}
    if "--android" in sys.argv:
        pong.RUNS = pong.RUNS.parent / "runs_android"
        settings = Path(__file__).resolve().parent / "android.json"
        if settings.exists():
            geometry = json.loads(settings.read_text())
            pong.GEOMETRY.update(geometry)
    import train                        # after RUNS, which it reads when imported
    train.STATE = pong.RUNS / "learner.json"

    logs = [log for log in map(read_log, saved_logs()) if log]
    logs = sorted(logs, key=lambda g: float(g[0][-1]["time"]), reverse=True)[:GAMES_USED]
    if not logs:
        return print("No saved games to learn from yet.")
    # what really happened, measured once with the starting settings
    games = [(log, [(t, x) for t, x in replay(*log)[3] if x is not None]) for log in logs]

    learner = train.Learner()
    current = {n: learner.best()[n] for n in PREDICTION}
    with ProcessPoolExecutor(initializer=set_up, initargs=(pong.RUNS, geometry)) as pool:
        def score(values):
            params = {**learner.best(), **values}
            parts = list(pool.map(score_game, [(log, truth, params) for log, truth in games]))
            return tuple(np.sum(parts, axis=0))

        best = score(current)
        total = sum(len(truth) for _, truth in games)
        print(f"{len(games)} games, {total} landings. Now: {best[0]:.0f} missed (weighted)")
        for shrink in (1.0, 0.5, 0.25):
            for name, (step, low, high) in PREDICTION.items():
                for sign in (1, -1):
                    value = float(np.clip(current[name] + sign * step * shrink, low, high))
                    result = score({**current, name: value})
                    # distance only settles ties, and must improve clearly
                    if result[0] < best[0] or (result[0] == best[0] and result[1] < 0.98 * best[1]):
                        best, current[name] = result, value
                        print(f"  {name} = {value:.2f}: {best[0]:.0f} missed")
                        break
    learner.s["fixed"] = current
    pong.RUNS.mkdir(exist_ok=True)
    learner.save()
    print("Saved:", {k: round(v, 2) for k, v in current.items()})


if __name__ == "__main__":
    main()