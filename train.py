#!/usr/bin/env python3
"""Play game after game and get better at it.

    python3 train.py            train (select the screen, then press right ⌥)
    python3 train.py --best     play on repeat with the best settings found so far
    python3 train.py --report   show progress

Two things are learned:
  1. Settings (aim, wall positions, speed...) by the cross-entropy method: try
     variations, keep those that earn the most reward, vary around those.
  2. A correction to the predicted landing spot, fitted to every landing seen.
     It is only switched on if it beats the plain physics on games it hasn't seen.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import emojipong as pong
import tune

STATE = pong.RUNS / "learner.json"
HISTORY = pong.RUNS / "learner_history.jsonl"
GAMES = pong.RUNS / "games.csv"
# every game plays the same rally, so one game each is enough to compare settings
POPULATION, ELITE, GAMES_EACH = 6, 2, 1
STORAGE_LIMIT = 5 * 1024 ** 3               # for runs/ and runs_android/ together
# only for looking into misses: nothing is ever learned from these
DISPOSABLE = ("log.csv", "miss.png", "last.png")
KEEP_NEWEST, KEEP_BEST = 20, 10             # games whose files are always kept
# Only what has to be tried on the phone is searched live: (starting spread, lowest,
# highest). tune.py works out the prediction settings from saved games instead.
SPACE = {"aim": (3, -15, 15), "deadband": (1.5, 0, 14), "max_speed": (500, 2500, 7000)}
# the order of the settings in learner.json files saved before this change
OLD_NAMES = ["aim", "left", "right", "top", "floor", "spread", "deadband", "max_speed", "lead"]
NAMES = list(SPACE)
LOW = np.array([SPACE[n][1] for n in NAMES], float)
HIGH = np.array([SPACE[n][2] for n in NAMES], float)
SIGMA = np.array([SPACE[n][0] for n in NAMES], float)


def reward(result):
    """One point per hit (as a log, so one lucky long game can't dominate), plus
    up to one point for catching near the middle of the paddle."""
    return float(np.log1p(result["hits"]) + result["centring"])


class Learner:
    def __init__(self):
        self.s = json.loads(STATE.read_text()) if STATE.exists() else None
        if self.s and len(self.s["mean"]) == len(OLD_NAMES):     # keep what it learned
            old = dict(zip(OLD_NAMES, self.s["best"] or self.s["mean"]))
            self.s.update(mean=[old[n] for n in NAMES], sigma=SIGMA.tolist(), population=[],
                          scores=[], best=None, best_score=None,
                          fixed={n: old[n] for n in tune.PREDICTION})
        # a search saved with a different set of settings is started again
        if not self.s or len(self.s["mean"]) != len(NAMES):
            self.s = {"generation": 0, "mean": [pong.DEFAULTS[n] for n in NAMES],
                      "sigma": SIGMA.tolist(), "population": [], "scores": [], "retries": 0,
                      "best": None, "best_score": None, "model": None}
        if not self.s["population"]:
            self.breed()

    def breed(self):
        rng = np.random.default_rng()
        mean, sigma = np.array(self.s["mean"]), np.array(self.s["sigma"])
        people = rng.normal(mean, sigma, (POPULATION, len(NAMES)))
        people[0] = mean                        # always re-test the current centre
        self.s["population"] = np.clip(people, LOW, HIGH).tolist()
        self.s["scores"] = [[] for _ in range(POPULATION)]

    def next(self):
        """-> (candidate number, settings): whoever has played fewest games."""
        i = min(range(POPULATION), key=lambda j: len(self.s["scores"][j]))
        return i, self.settings(self.s["population"][i])

    def best(self):
        return self.settings(self.s["best"] or self.s["mean"])

    def settings(self, searched):
        return {**pong.DEFAULTS, **self.s.get("fixed", {}), **dict(zip(NAMES, searched))}

    def learn(self, i, result):
        """Record a game. Returns False if it wasn't a fair test."""
        if result["hits"] == 0:
            return False                        # something broke: says nothing about settings
        unfair = result["ended"] == "stopped" or result["stalled"]
        if unfair and (result["ended"] == "stopped" or self.s["retries"] < 2):
            self.s["retries"] += result["stalled"]
            return False
        self.s["retries"] = 0
        self.s["scores"][i].append(reward(result))
        if min(map(len, self.s["scores"])) >= GAMES_EACH:
            self.evolve()
        return True

    def evolve(self):
        score = np.array([np.mean(v) for v in self.s["scores"]])
        order = np.argsort(score)[::-1]
        people = np.array(self.s["population"])
        elite = people[order[:ELITE]]
        mean = 0.3 * np.array(self.s["mean"]) + 0.7 * elite.mean(axis=0)
        sigma = 0.3 * np.array(self.s["sigma"]) + 0.7 * elite.std(axis=0)
        # the centre is replayed every generation, so it's the steadiest yardstick
        if self.s["best_score"] is None or score[0] > self.s["best_score"]:
            self.s["best"], self.s["best_score"] = people[0].tolist(), float(score[0])
        self.s["generation"] += 1
        with HISTORY.open("a") as f:
            f.write(json.dumps({"generation": self.s["generation"], "centre_score": score[0],
                                "population": self.s["population"], "scores": self.s["scores"]}) + "\n")
        self.s.update(mean=mean.tolist(), sigma=np.maximum(sigma, SIGMA * 0.2).tolist())
        self.breed()

    def fit_model(self):
        """Ridge regression on every landing ever logged, cross-validated by game."""
        games = []
        for path in sorted(pong.RUNS.glob("**/landings.csv")):
            rows = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
            if rows.size:
                rows = rows[np.abs(rows[:, -1]) < 60]     # drop tracking glitches
                games.append(rows)
        if len(games) < 5 or sum(map(len, games)) < 300:
            return "model: collecting data"

        def fit(data):
            x, y = data[:, :-1], data[:, -1]
            return np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ y)

        plain, learned, n = 0.0, 0.0, 0
        for fold in range(5):
            train = np.vstack([g for i, g in enumerate(games) if i % 5 != fold])
            test = np.vstack([g for i, g in enumerate(games) if i % 5 == fold])
            w = fit(train)
            plain += np.abs(test[:, -1]).sum()
            learned += np.abs(test[:, -1] - np.clip(test[:, :-1] @ w, -20, 20)).sum()
            n += len(test)
        use = learned < 0.95 * plain
        self.s["model"] = fit(np.vstack(games)).tolist() if use else None
        return (f"model: {'ON' if use else 'off'} (error {plain / n:.1f} px physics, "
                f"{learned / n:.1f} px corrected)")

    def save(self):
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s))
        tmp.replace(STATE)              # never leaves a half-written file


def record(row):
    if GAMES.exists():                          # columns changed: keep the old file
        with GAMES.open() as f:
            if next(csv.reader(f), None) != list(row):
                GAMES.rename(GAMES.with_name(time.strftime("games-%Y%m%d-%H%M%S.csv")))
    new = not GAMES.exists()
    with GAMES.open("a", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(row))
        if new:
            out.writeheader()
        out.writerow(row)


def prune(limit=STORAGE_LIMIT, folders=None):
    """Once the saved runs pass the limit, delete the diagnostic files of the
    least useful games: fewest hits first, then oldest. Everything that training
    reads (landings, game list, learner) is kept. Returns the bytes freed."""
    if folders is None:
        here = Path(pong.__file__).resolve().parent
        folders = [here / "runs", here / "runs_android"]
    sizes = {p: p.stat().st_size for folder in folders for p in folder.rglob("*") if p.is_file()}
    total = sum(sizes.values())
    if total <= limit:
        return 0
    hits = {}
    for folder in folders:
        for listing in folder.glob("games*.csv"):
            with listing.open() as f:
                hits.update({folder / r["folder"]: int(r["hits"]) for r in csv.DictReader(f)})
    games = {}                              # game folder -> its disposable files
    for path in sizes:
        if path.name in DISPOSABLE:
            games.setdefault(path.parent, []).append(path)
    age = {g: max(p.stat().st_mtime for p in files) for g, files in games.items()}
    keep = set(sorted(games, key=age.get, reverse=True)[:KEEP_NEWEST])
    keep |= set(sorted(games, key=lambda g: hits.get(g, 0), reverse=True)[:KEEP_BEST])
    freed = 0
    # go a little under the limit, so this doesn't run again after every game
    for game in sorted(set(games) - keep, key=lambda g: (hits.get(g, 0), age[g])):
        if total - freed <= 0.9 * limit:
            break
        for path in games[game]:
            path.unlink(missing_ok=True)
            freed += sizes[path]
    return freed


class Trainer(pong.App):
    def play(self):
        pong.RUNS.mkdir(exist_ok=True)
        if not (pong.RUNS / "rally.json").exists():
            print(tune.build_rally())           # learn from the games already saved
        learner = Learner()
        frozen = "--best" in sys.argv
        session = pong.RUNS / time.strftime("session-%Y%m%d-%H%M%S")
        number, failures, region = 0, 0, None
        while not self.stop.is_set():
            # presses Play again; the window stays put, so line up only once
            found = pong.prepare(region or self.region, self.stop)
            if not found:
                self.message = "Stopped." if self.stop.is_set() else \
                    "Can't find the game or Play again. Training stopped."
                return
            region = region or found
            i, params = (-1, learner.best()) if frozen else learner.next()
            number += 1
            with pong.capturing(region) as (capture, size):
                out = session / f"game_{number:04d}"
                result = pong.play_game(capture, region, size, self.stop, out,
                                        params, learner.s["model"])
            counted, note = False, ""
            generation = learner.s["generation"]
            failures = failures + 1 if result["hits"] == 0 else 0
            if not frozen and result["ended"] != "no_paddle" and failures < 3:
                counted = learner.learn(i, result)
                note = learner.fit_model()
                learner.save()
            record({"when": time.strftime("%Y-%m-%d %H:%M:%S"), "folder": f"{session.name}/{out.name}",
                    "generation": generation, "candidate": i, **result,
                    "reward": round(reward(result), 3), "counted": counted,
                    "model": learner.s["model"] is not None,
                    **{n: round(params[n], 2) for n in pong.DEFAULTS}})
            freed = prune()
            if freed:
                print(f"Storage limit reached: freed {freed / 1024 ** 2:.0f} MB of old game files.")
            self.message = (f"Game {number}: {result['hits']} hits"
                            f"{' (picture froze)' if result['stalled'] else ''}. "
                            f"Memory right {result['recall_right']}/{result['recalled']}. {note}")
            print(self.message)
            if failures >= 3:
                self.message = "Three games with no hits: something is wrong. Training stopped."
                return
            time.sleep(2)               # let the game-over screen settle
        self.message = "Stopped."


def report():
    hits = []
    for path in sorted(pong.RUNS.glob("games*.csv")):   # older files sort first
        with path.open() as f:
            hits += [int(r["hits"]) for r in csv.DictReader(f)]
    if not hits:
        return print("No games yet.")
    print(f"{len(hits)} games, best {max(hits)} hits")
    for a in range(0, len(hits), 16):
        block = hits[a:a + 16]
        print(f"  games {a + 1:>4}-{a + len(block):<4} median {np.median(block):6.1f}   best {max(block)}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        pong.request_permissions()
        Trainer().run()