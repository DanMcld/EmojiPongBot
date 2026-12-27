#!/usr/bin/env python3
"""Plot what the autoplayer has recorded, and save the graphs.

    python3 plot.py

Pick a phone, a set of data and what to put on each axis; the graph redraws as
you choose. "Open a CSV file" plots any other log.
"""
import csv
import functools
import json
import math
import os
import subprocess
import sys
import time
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PHONES = {"iPhone": HERE / "runs", "Android": HERE / "runs_android"}
GAMES, GENERATIONS = "All training games", "Training generations"
FRAMES, LANDINGS = "One game: frame by frame", "One game: landing predictions"
CUSTOM = "CSV file you opened"
CHARTS = ("Line", "Scatter", "Histogram")
MISSING = ("ball_x", "ball_y", "paddle_x")      # logged as -1 when not seen
# games*.csv columns that may already hold a game's length, in seconds
DURATIONS = ("seconds", "duration", "duration_s", "elapsed")
CUMULATIVE = ("cumulative_time", "cumulative_seconds", "cumulative_minutes")
# dataset: (x axis, y axes, chart, rolling average)
DEFAULT_VIEW = {
    GAMES: ("game", ["hits"], "Line", 16),
    GENERATIONS: ("generation", ["centre_score", "best_score"], "Line", 1),
    FRAMES: ("time", ["ball_x", "target"], "Line", 1),
    LANDINGS: (None, ["residual"], "Histogram", 1),
}


def number(text):
    """A cell as a float; True/False count as 1/0. None if it isn't a number."""
    if text in ("True", "False"):
        return float(text == "True")
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def columns(rows):
    """Rows of text -> {name: [floats]} for every column that holds numbers."""
    table = {}
    for name in dict.fromkeys(k for row in rows for k in row if k):
        values = [number(row.get(name)) for row in rows]
        filled = [row.get(name) for row in rows if row.get(name) not in (None, "")]
        if filled and all(number(v) is not None for v in filled):
            table[name] = [math.nan if v is None else v for v in values]
    return table


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def game_rows(runs):
    """Every training game, oldest first (older lists were renamed games-*.csv)."""
    return [row for path in sorted(runs.glob("games*.csv")) for row in read_csv(path)]


def game_seconds(row, runs):
    """How long one game lasted, from its row or else its log. NaN if unknown."""
    for name in DURATIONS:
        value = number(row.get(name))
        if value is not None and math.isfinite(value) and value >= 0:
            return value
    log = runs / row["folder"] / "log.csv" if row.get("folder") else None
    if not (log and log.is_file()):
        return math.nan
    stat = log.stat()
    return log_seconds(log, stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=None)
def log_seconds(log, changed, size):
    """Length of one log. changed and size make an edited log be read again."""
    times = [number(frame.get("time")) for frame in read_csv(log)]
    times = [t for t in times if t is not None and math.isfinite(t)]
    return max(times) - min(times) if times else math.nan


def time_unit(seconds):
    """The unit that keeps a total readable -> (name, seconds in one)."""
    for name, size, least in (("days", 86400, 2 * 86400), ("hours", 3600, 2 * 3600),
                              ("minutes", 60, 2 * 60)):
        if seconds >= least:
            return name, size
    return "seconds", 1


def training_time(rows, runs):
    """Time columns for the games list: each game's length and the running total."""
    lengths = [game_seconds(row, runs) for row in rows]
    if all(math.isnan(s) for s in lengths):
        return {}                   # a flat line at zero would be misleading
    total, totals = 0.0, []
    for seconds in lengths:
        total += 0 if math.isnan(seconds) else seconds
        totals.append(total)
    size = time_unit(total)[1]
    return {"game_seconds": lengths, "cumulative_time": [t / size for t in totals],
            "cumulative_seconds": totals,
            "cumulative_minutes": [t / 60 for t in totals]}


def game_folder(row, runs):
    """Where a game's log is kept, or None if that folder has gone."""
    folder = runs / row["folder"] if row.get("folder") else None
    return folder if folder and folder.is_dir() else None


def pick_games(rows, runs, last, wanted):
    """Choose games to export from the last `last` played.

    wanted is {"best"/"worst"/"middle": how many}. A game is only picked once.
    -> ([(kind, folder, hits)], number of those games that have no folder)
    """
    pool, seen, gone = [], set(), 0
    for row in reversed(rows[-last:]):          # newest first, so it wins a tie
        folder, hits = game_folder(row, runs), number(row.get("hits"))
        inside = folder and runs.resolve() in folder.resolve().parents
        if not inside:
            gone += 1
        elif hits is not None and math.isfinite(hits) and folder not in seen:
            seen.add(folder)
            pool.append((folder, hits))
    pool.sort(key=lambda game: game[1], reverse=True)
    left, chosen = list(range(len(pool))), []  # positions in the ranking
    for kind in ("best", "worst", "middle"):
        if kind == "best":
            order = left
        elif kind == "worst":
            order = left[::-1]
        else:
            order = sorted(left, key=lambda i: abs(i - (len(pool) - 1) / 2))
        take = order[:wanted.get(kind, 0)]
        chosen += [(kind, *pool[i]) for i in take]
        left = [i for i in left if i not in take]
    return chosen, gone


def write_zip(path, chosen):
    """Zip the chosen game folders straight into best/, worst/ and middle/.

    Session folders are left out. Games from different sessions that share a
    name are numbered -2, -3, ... so they don't overwrite each other.
    """
    path = Path(path)
    part = path.with_name(path.name + ".part")  # no half-written zip if it fails
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as zipped:
            used = set()
            for kind, folder, _ in chosen:
                name, copy = folder.name, 2
                while (kind, name.lower()) in used:
                    name, copy = f"{folder.name}-{copy}", copy + 1
                used.add((kind, name.lower()))
                for file in sorted(folder.rglob("*")):
                    if file.is_file() and file.resolve() not in (path.resolve(), part.resolve()):
                        inside = file.relative_to(folder)
                        zipped.write(file, Path(kind, name, inside))
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def open_folder(folder):
    """Show a folder in the system's file manager."""
    if sys.platform == "win32":
        os.startfile(folder)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])


def duration(seconds):
    if math.isnan(seconds):
        return "not recorded"
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    return f"{minutes}m {secs}s" if minutes else f"{seconds:.1f}s"


def duration_words(seconds):
    """A refresh interval, such as 2m 30s."""
    minutes, secs = divmod(seconds, 60)
    return " ".join(part for part in (f"{minutes}m" if minutes else "",
                                      f"{secs}s" if secs else "") if part)


def describe(table, rows, i, runs, window):
    """The hover text for game number i + 1."""
    def value(name):
        return table[name][i] if name in table else math.nan

    lines = [f"Game {i + 1}", f"Hits: {value('hits'):g}",
             f"Playtime: {duration(value('game_seconds'))}"]
    seconds = value("game_seconds")
    if seconds > 0:
        lines.append(f"Hits per minute: {value('hits') * 60 / seconds:.1f}")
    if window > 1:
        lines.append(f"Average of {window}: {rolling(table['hits'][:i + 1], window)[-1]:.1f}")
    if not math.isnan(value("generation")):
        lines.append(f"Generation: {value('generation'):g}")
    if "cumulative_seconds" in table:
        lines.append(f"Training time so far: {duration(value('cumulative_seconds'))}")
    # whatever else the games list records
    shown = {"hits", "generation", "folder", *DURATIONS}
    lines += [f"{k}: {v}" for k, v in rows[i].items() if k and v and k not in shown][:6]
    if rows[i].get("folder"):
        lines.append(f"Folder: {rows[i]['folder']}")
    lines.append("Click to open the folder" if game_folder(rows[i], runs)
                 else "Folder no longer there")
    return "\n".join(lines)


def load(dataset, runs, game=None, path=None, rows=None):
    """-> {column name: [values]}; empty if there is nothing to show."""
    table = read_table(dataset, runs, game, path, rows)
    if "generation" in table:           # part of a generation means nothing
        table["generation"] = [math.floor(v) if math.isfinite(v) else v
                               for v in table["generation"]]
    return table


def read_table(dataset, runs, game, path, kept):
    """The columns as they were recorded."""
    if dataset == GAMES:
        rows = game_rows(runs)
        if kept is not None:
            kept[:] = rows          # the text behind each point, for hovering
        table = columns(rows)
        if table:
            table = {"game": list(range(1, len(rows) + 1)), **training_time(rows, runs), **table}
        return table
    if dataset == GENERATIONS:
        history = runs / "learner_history.jsonl"
        rows = []
        for line in history.read_text().splitlines() if history.exists() else []:
            entry = json.loads(line)
            means = sorted(sum(s) / len(s) for s in entry["scores"] if s)
            if means:
                rows.append({"generation": entry["generation"],
                             "centre_score": entry["centre_score"], "best_score": means[-1],
                             "median_score": means[len(means) // 2]})
        return columns(rows)
    if dataset == CUSTOM:
        table = columns(read_csv(path)) if path else {}
    else:
        name = "log.csv" if dataset == FRAMES else "bounces.csv"
        table = columns(read_csv(runs / game / name)) if game else {}
    for name in MISSING:
        if name in table:
            table[name] = [math.nan if v == -1 else v for v in table[name]]
    return table


def list_games(runs, dataset):
    """Game folders that still have the file this dataset needs, newest first."""
    name = "log.csv" if dataset == FRAMES else "bounces.csv"
    found = [p.parent for p in runs.glob(f"*/{name}")] + [p.parent for p in runs.glob(f"*/*/{name}")]
    found.sort(key=lambda g: (g / name).stat().st_mtime, reverse=True)
    hits = {row.get("folder"): row.get("hits") for row in game_rows(runs)}
    labels = {}
    for folder in found:
        key = folder.relative_to(runs).as_posix()
        labels[f"{key}  ({hits[key]} hits)" if key in hits else key] = key
    return labels


def rolling(values, window):
    """Trailing average that skips gaps."""
    out = []
    for i in range(len(values)):
        near = [v for v in values[max(0, i - window + 1):i + 1] if not math.isnan(v)]
        out.append(sum(near) / len(near) if near else math.nan)
    return out


def clear(axes):
    """Empty the graph, including any right-hand time axis from the last draw."""
    for other in list(axes.figure.axes):
        if other is not axes and other.get_label() == "time":
            other.remove()
    axes.clear()


def shade_generations(axes, across, generations, x):
    """Grey columns behind the odd generations; even ones stay white."""
    if x == "generation":               # one column centred on each number
        spans = [(g - 0.5, g + 0.5) for g in sorted(set(generations)) if g % 2 == 1]
    else:
        points = [(a, g) for a, g in zip(across, generations)
                  if math.isfinite(a) and math.isfinite(g)]
        # columns only make sense if x never goes backwards (game, time)
        if len(points) < 2 or any(b[0] < a[0] for a, b in zip(points, points[1:])):
            return
        starts = [p for i, p in enumerate(points) if i == 0 or p[1] != points[i - 1][1]]
        end = 2 * points[-1][0] - points[-2][0]     # give the last game its width
        edges = [a for a, _ in starts[1:]] + [end]
        spans = [(a, b) for (a, g), b in zip(starts, edges) if g % 2 == 1]
    for left, right in spans:
        axes.axvspan(left, right, color="0.9", linewidth=0, zorder=0)


def zoom(figure, px, py, scale):
    """Shrink (scale < 1) or grow the view, keeping what is under (px, py) still."""
    views = []
    for axes in figure.axes:            # work every view out before changing any
        box = axes.bbox
        corners = [(px + (a - px) * scale, py + (b - py) * scale)
                   for a, b in ((box.x0, box.y0), (box.x1, box.y1))]
        views.append((axes, axes.transData.inverted().transform(corners)))
    for axes, ((left, bottom), (right, top)) in views:
        axes.set_xlim(left, right)
        axes.set_ylim(bottom, top)


def draw(axes, table, x, ys, chart, window):
    """Draw the chosen columns. x may be None, meaning the row number."""
    clear(axes)

    def title_of(name):
        if name == "cumulative_time" and "cumulative_seconds" in table:
            return f"{name} ({time_unit(table['cumulative_seconds'][-1])[0]})"
        return name

    if chart == "Histogram":
        data = [[v for v in table[y] if not math.isnan(v)] for y in ys]
        axes.hist(data, bins=30, label=ys)
        axes.set_xlabel(", ".join(map(title_of, ys)))
        axes.set_ylabel("count")
    else:
        across = table[x] if x else list(range(1, len(table[ys[0]]) + 1))
        # running totals get their own scale, so they don't flatten everything else
        times = [y for y in ys if y in CUMULATIVE]
        others = [y for y in ys if y not in CUMULATIVE]
        if "generation" in table and "generation" in (x, *ys):
            shade_generations(axes, across, table["generation"], x)
        right = axes.twinx() if times and others else None
        if right:
            right.set_label("time")
            right.set_ylabel(", ".join(map(title_of, times)))
        for y in ys:
            target = right if right and y in times else axes
            # a fixed colour: the second axis would otherwise repeat the first's
            fixed = {"color": f"C{ys.index(y)}"}
            smooth = window > 1 and y not in CUMULATIVE and y != "generation"
            if chart == "Line":
                line, = target.plot(across, table[y], linewidth=1, alpha=0.35 if smooth else 1,
                                  label=title_of(y), **fixed,
                                    drawstyle="steps-post" if y == "generation" else "default",
                                    marker="o" if y == "hits" else None, markersize=4)
                colour = line.get_color()
            else:
                colour = target.scatter(across, table[y], s=14, alpha=0.6, label=title_of(y),
                                        **fixed).get_facecolor()[0]
            if smooth:
                target.plot(across, rolling(table[y], window), linewidth=2, color=colour,
                          label=f"{y} (average of {window})")
        axes.set_xlabel(title_of(x or "row"))
        axes.set_ylabel(", ".join(map(title_of, others or times)))
        if x in ("game", "generation"):
            # min_n_ticks=1: otherwise a very short range falls back to decimals
            axes.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        if others == ["generation"]:
            axes.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axes.grid(alpha=0.3)
    if len(ys) > 1 or window > 1:
        handles, labels = [], []
        for each in axes.figure.axes:
            found = each.get_legend_handles_labels()
            handles += found[0]
            labels += found[1]
        # on the top axes, so the other axes' lines don't cover it
        axes.figure.axes[-1].legend(handles, labels)


class App:
    def __init__(self, root):
        self.root, self.table, self.games, self.path = root, {}, {}, None
        self.rows, self.points, self.tip, self.hovered = [], [], None, None
        self.full, self.timer, self.dragging = [], None, False
        self.grab = None             # where a middle-button pan started
        root.title("Autoplayer graphs")
        root.geometry("1100x700")

        panel = ttk.Frame(root, padding=10)
        panel.pack(side="left", fill="y")

        def label(text):
            ttk.Label(panel, text=text).pack(anchor="w", pady=(10, 2))

        def combo(values, command, width=30):
            box = ttk.Combobox(panel, values=values, state="readonly", width=width)
            box.pack(fill="x")
            box.bind("<<ComboboxSelected>>", lambda _: command())
            return box

        label("Phone")
        self.phone = combo(list(PHONES), self.change_data)
        self.phone.set("Android")
        label("Data")
        self.dataset = combo(list(DEFAULT_VIEW), self.change_data)
        self.dataset.set(GAMES)
        label("Game (newest first)")
        self.game = combo([], self.change_game)
        ttk.Button(panel, text="Open a CSV file...", command=self.open_file).pack(fill="x", pady=(8, 0))

        label("Chart")
        self.chart = combo(CHARTS, self.redraw)
        label("Across (x)")
        self.x = combo([], self.redraw)
        label("Plot (y): click to add or remove")
        box = ttk.Frame(panel)
        box.pack(fill="both", expand=True)
        self.y = tk.Listbox(box, selectmode="multiple", exportselection=False, height=8)
        scroll = ttk.Scrollbar(box, command=self.y.yview)
        self.y.config(yscrollcommand=scroll.set)
        self.y.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.y.bind("<<ListboxSelect>>", lambda _: self.redraw())

        label("Rolling average (1 = off)")
        self.window = tk.StringVar(value="1")
        ttk.Spinbox(panel, from_=1, to=500, textvariable=self.window).pack(fill="x")
        self.window.trace_add("write", lambda *_: self.redraw())

        ttk.Button(panel, text="Reload data", command=self.reload).pack(fill="x", pady=(14, 4))
        self.auto = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Auto-refresh data", variable=self.auto,
                        command=self.schedule).pack(anchor="w")
        self.every = 60             # seconds between refreshes
        self.every_text = ttk.Label(panel, text=f"Every {duration_words(self.every)}")
        self.every_text.pack(anchor="w")
        slider = ttk.Scale(panel, from_=10, to=600, command=self.set_every)
        slider.set(self.every)
        slider.pack(fill="x")
        self.status = ttk.Label(panel, text="")
        self.status.pack(anchor="w")
        ttk.Button(panel, text="Save graph...", command=self.save).pack(fill="x", pady=(4, 0))
        ttk.Button(panel, text="Export games...", command=self.export_menu).pack(fill="x", pady=(4, 0))

        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)
        self.figure = Figure(layout="constrained")
        self.axes = self.figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right)     # zoom and pan
        self.canvas.mpl_connect("motion_notify_event", self.hover)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.canvas.mpl_connect("scroll_event", self.scroll)
        self.canvas.mpl_connect("button_release_event", self.release)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.change_data()

    def change_data(self):
        """A different phone or dataset was chosen: list its games and reload."""
        dataset = self.dataset.get()
        per_game = dataset in (FRAMES, LANDINGS)
        self.games = list_games(PHONES[self.phone.get()], dataset) if per_game else {}
        current = self.game.get()
        self.game.config(values=list(self.games), state="readonly" if per_game else "disabled")
        self.game.set(current if current in self.games else next(iter(self.games), ""))
        self.change_game()

    def change_game(self):
        dataset = self.dataset.get()
        self.rows = []
        try:
            self.table = load(dataset, PHONES[self.phone.get()],
                              self.games.get(self.game.get()), self.path, self.rows)
        except (OSError, ValueError, KeyError, csv.Error) as error:
            self.table = {}
            messagebox.showerror("Couldn't read the data", str(error))
        names = list(self.table)
        x, ys, chart, window = DEFAULT_VIEW.get(
            dataset, (names[0] if names else None, names[1:2] or names[:1], "Line", 1))
        self.x.config(values=names)
        self.x.set(x if x in names else "")
        self.y.delete(0, "end")
        for i, name in enumerate(names):
            self.y.insert("end", name)
            if name in ys:
                self.y.selection_set(i)
                self.y.see(i)
        self.chart.set(chart)
        self.window.set(str(window))        # this redraws
        self.redraw()

    def reload(self, auto=False):
        """Read the data again, keeping every choice and any zoom or pan."""
        dataset, runs = self.dataset.get(), PHONES[self.phone.get()]
        per_game = dataset in (FRAMES, LANDINGS)
        rows = []
        try:
            games = list_games(runs, dataset) if per_game else {}
            # match on the folder: the label changes as the hit count does
            chosen = self.games.get(self.game.get())
            label = next((text for text, key in games.items() if key == chosen),
                         next(iter(games), ""))
            table = load(dataset, runs, games.get(label), self.path, rows)
        except (OSError, ValueError, KeyError, csv.Error) as error:
            # often a file caught half-written, so keep the graph that's there
            self.status.config(text=f"Reload failed {time.strftime('%H:%M:%S')}")
            if not auto:
                messagebox.showerror("Couldn't read the data", str(error))
            return
        if auto and self.table and not table:
            return

        view, full = self.view(), self.full
        x, ys = self.x.get(), [self.y.get(i) for i in self.y.curselection()]
        scrolled = self.y.yview()[0]
        old_unit = self.unit()
        self.games, self.rows, self.table = games, rows, table
        self.game.config(values=list(games))
        self.game.set(label)
        names = list(table)
        self.x.config(values=names)
        self.x.set(x if x in names else "")
        self.y.delete(0, "end")
        for i, name in enumerate(names):
            self.y.insert("end", name)
            if name in ys:
                self.y.selection_set(i)
        self.y.yview_moveto(scrolled)
        self.redraw()
        self.restore(view, full, old_unit / self.unit())
        self.status.config(text=f"Reloaded {time.strftime('%H:%M:%S')}")

    def view(self):
        """The limits of each axis as they are now."""
        return [(axes.get_xlim(), axes.get_ylim()) for axes in self.figure.axes]

    def unit(self):
        """Seconds in one step of cumulative_time."""
        totals = self.table.get("cumulative_seconds")
        return time_unit(totals[-1])[1] if totals else 1

    def restore(self, view, full, rescale):
        """Put back a zoom or pan. An untouched view is left to fit the new data."""
        untouched = len(view) == len(full) and all(
            math.isclose(a, b) for now, then in zip(view, full)
            for new, old in zip(now, then) for a, b in zip(new, old))
        if untouched or len(view) != len(self.figure.axes):
            return
        self.toolbar.push_current()         # the full view, for the Home button
        ys = [self.y.get(i) for i in self.y.curselection()]
        for axes, (across, up) in zip(self.figure.axes, view):
            # cumulative_time may have moved from, say, minutes to hours
            if self.x.get() == "cumulative_time":
                across = [v * rescale for v in across]
            timed = axes.get_label() == "time" or all(y in CUMULATIVE for y in ys)
            if timed and "cumulative_time" in ys:
                up = [v * rescale for v in up]
            axes.set_xlim(across)
            axes.set_ylim(up)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def set_every(self, value):
        seconds = 10 * round(float(value) / 10)
        if seconds != self.every:
            self.every = seconds
            self.every_text.config(text=f"Every {duration_words(seconds)}")
            self.schedule()

    def schedule(self):
        """Start, restart or stop the auto-refresh countdown."""
        if self.timer:
            self.root.after_cancel(self.timer)
        self.timer = (self.root.after(self.every * 1000, self.auto_reload)
                      if self.auto.get() else None)

    def auto_reload(self):
        self.timer = None
        try:
            if not self.dragging:       # don't pull the graph from under a drag
                self.reload(auto=True)
        finally:
            self.schedule()

    def release(self, event):
        self.dragging = False
        if self.grab and event.button == 2:
            self.grab = None
            self.toolbar.push_current()         # lets Back undo the pan

    def export_menu(self):
        """A window for zipping up the best, worst and middle recent games."""
        phone = self.phone.get()
        runs = PHONES[phone]
        try:
            rows = game_rows(runs)
        except (OSError, ValueError, csv.Error) as error:
            return messagebox.showerror("Couldn't read the games", str(error))
        if not rows:
            return messagebox.showinfo("Nothing to export", f"No {phone} games recorded yet.")

        menu = tk.Toplevel(self.root)
        menu.title(f"Export {phone} games")
        menu.transient(self.root)
        menu.resizable(False, False)
        body = ttk.Frame(menu, padding=12)
        body.pack(fill="both", expand=True)

        def slider(row, column, most, start, variable):
            variable.set(start)
            tk.Scale(body, from_=1, to=most, orient="horizontal", length=220,
                     variable=variable, command=lambda _: preview()).grid(
                         row=row, column=column, sticky="ew")

        ticks, counts, ready = {}, {}, set()
        for i, kind in enumerate(("best", "worst", "middle")):
            ticks[kind], counts[kind] = tk.BooleanVar(value=kind == "best"), tk.IntVar()
            ttk.Checkbutton(body, text=kind.capitalize(), variable=ticks[kind],
                            command=lambda: preview()).grid(row=i, column=0, sticky="w")
            slider(i, 1, 5, 1, counts[kind])
        ttk.Label(body, text="From the last\n... games").grid(row=3, column=0, sticky="w")
        last = tk.IntVar()
        slider(3, 1, len(rows), min(30, len(rows)), last)
        summary = ttk.Label(body, wraplength=320)
        ready.add("summary")
        summary.grid(row=4, column=0, columnspan=2, sticky="w", pady=8)

        def picked():
            wanted = {kind: counts[kind].get() for kind in ticks if ticks[kind].get()}
            return pick_games(rows, runs, last.get(), wanted)

        def preview():
            if "summary" not in ready:          # sliders call this while being built
                return
            chosen, gone = picked()
            text = "; ".join(
                f"{kind}: {', '.join(f'{h:g}' for k, _, h in chosen if k == kind)} hits"
                for kind in ticks if any(k == kind for k, _, _ in chosen))
            text = f"{len(chosen)} game(s) to export. {text}"
            if gone:
                text += f"\n{gone} of the last {last.get()} have no folder and are left out."
            summary.config(text=text)

        def export():
            chosen, _ = picked()
            if not chosen:
                return messagebox.showinfo("Nothing to export", "Tick at least one box, "
                                           "and check those games still have folders.",
                                           parent=menu)
            path = filedialog.asksaveasfilename(
                parent=menu, defaultextension=".zip",
                initialfile=f"{phone.lower()}-games-{time.strftime('%Y-%m-%d_%H-%M-%S')}.zip",
                filetypes=[("Zip file", "*.zip")])
            if not path:
                return
            try:
                write_zip(path, chosen)
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                return messagebox.showerror("Couldn't export", str(error), parent=menu)
            menu.destroy()
            messagebox.showinfo("Exported", f"Saved {len(chosen)} game(s) to\n{path}")

        ttk.Button(body, text="Export...", command=export).grid(row=5, column=1, sticky="e")
        ttk.Button(body, text="Cancel", command=menu.destroy).grid(row=5, column=0, sticky="w")
        preview()

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*")])
        if path:
            self.path = path
            self.dataset.config(values=[*DEFAULT_VIEW, CUSTOM])
            self.dataset.set(CUSTOM)
            self.change_data()

    def title(self):
        dataset = self.dataset.get()
        if dataset == CUSTOM:
            return Path(self.path).name
        game = self.games.get(self.game.get())
        title = f"{self.phone.get()}: {dataset.lower()}" + (f"\n{game}" if game else "")
        used = [self.x.get(), *(self.y.get(i) for i in self.y.curselection())]
        if dataset == GAMES and any(name in CUMULATIVE for name in used):
            untimed = sum(math.isnan(s) for s in self.table.get("game_seconds", []))
            if untimed:
                title += f"\n{untimed} game(s) with no recorded time are not in the total"
        return title

    def redraw(self):
        if not hasattr(self, "canvas"):
            return
        names = [self.y.get(i) for i in self.y.curselection()]
        x = self.x.get() or None
        try:
            window = max(1, int(self.window.get()))
        except ValueError:          # half-typed
            return
        self.points, self.tip, self.hovered = [], None, None
        self.grab = None
        self.toolbar.update()       # forget the last graph's zoom history
        if self.table and names:
            draw(self.axes, self.table, x, names, self.chart.get(), window)
            self.axes.set_title(self.title())
            self.points = self.hit_points(x, names)
        else:
            clear(self.axes)
            self.axes.set_axis_off()
            why = ("Choose something to plot from the list." if self.table else
                   "No data here yet.\nTrain first, pick another phone, or open a CSV file.")
            self.axes.text(0.5, 0.5, why, ha="center", va="center", transform=self.axes.transAxes)
        if self.table and names:
            self.axes.set_axis_on()
        self.full = self.view()
        self.canvas.draw_idle()

    def hit_points(self, x, names):
        """(row, axes, x, y) for every point on the plain hits line."""
        if not (self.rows and "hits" in names and self.chart.get() != "Histogram"):
            return []
        across = self.table[x] if x else range(1, len(self.table["hits"]) + 1)
        return [(i, self.axes, a, b) for i, (a, b) in enumerate(zip(across, self.table["hits"]))
                if math.isfinite(a) and math.isfinite(b)]

    def point_at(self, event):
        """The point under the mouse, within a few pixels, or None."""
        if event.x is None or not self.points:
            return None
        spots = self.axes.transData.transform([(a, b) for _, _, a, b in self.points])
        far, point = min(((math.hypot(px - event.x, py - event.y), point)
                          for (px, py), point in zip(spots, self.points)), key=lambda p: p[0])
        return point if far <= 6 * self.figure.dpi / 100 and event.inaxes else None

    def start_pan(self, event):
        """Remember the view as it was when the middle button went down."""
        if not (event.inaxes and self.table):
            return
        if self.tip:
            self.tip.remove()
        self.tip = self.hovered = None
        views = [(axes, axes.transData.inverted().frozen(), axes.bbox.get_points().copy())
                 for axes in self.figure.axes]
        self.grab = (event.x, event.y, views)
        if self.toolbar._nav_stack() is None:
            self.toolbar.push_current()         # so Home returns to the full graph

    def pan(self, event):
        """Move the graph with the mouse."""
        x, y, views = self.grab
        for axes, to_data, corners in views:
            (left, bottom), (right, top) = to_data.transform(corners - (event.x - x, event.y - y))
            axes.set_xlim(left, right)
            axes.set_ylim(bottom, top)
        self.canvas.draw_idle()

    def hover(self, event):
        if self.grab:
            return self.pan(event)
        point = self.point_at(event)
        row = point[0] if point else None
        if row == self.hovered:
            return
        self.hovered = row
        if self.tip:
            self.tip.remove()
            self.tip = None
        if point:
            i, axes, a, b = point
            # open towards the middle, so the box stays on the graph
            right, top = event.x > self.figure.bbox.width / 2, event.y > self.figure.bbox.height / 2
            window = max(1, int(self.window.get() or 1))
            self.tip = self.figure.axes[-1].annotate(
                describe(self.table, self.rows, i, PHONES[self.phone.get()], window),
                xy=(a, b), xycoords=axes.transData, textcoords="offset points",
                xytext=(-12 if right else 12, -12 if top else 12),
                ha="right" if right else "left", va="top" if top else "bottom",
                fontsize=9, zorder=10, annotation_clip=False,
                bbox={"boxstyle": "round", "fc": "white", "ec": "0.5"})
            self.tip.set_in_layout(False)       # don't resize the graph to fit it
        self.canvas.draw_idle()

    def scroll(self, event):
        """Wheel up zooms in on the mouse, wheel down zooms back out."""
        if not (event.inaxes and self.table and event.step):
            return
        if self.tip:
            self.tip.remove()
        self.tip = self.hovered = None
        if self.toolbar._nav_stack() is None:
            self.toolbar.push_current()         # so Home returns to the full graph
        zoom(self.figure, event.x, event.y, 0.8 if event.step > 0 else 1.25)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def click(self, event):
        self.dragging = True
        if event.button == 2:           # middle button: pan, whatever the toolbar mode
            return self.start_pan(event)
        point = self.point_at(event)
        if not point or event.button != 1 or self.toolbar.mode:     # zooming or panning
            return
        self.dragging = False
        folder = game_folder(self.rows[point[0]], PHONES[self.phone.get()])
        if not folder:
            return messagebox.showinfo("Folder not found", "That game's folder is no longer there.")
        try:
            open_folder(folder)
        except OSError as error:
            messagebox.showerror("Couldn't open the folder", str(error))

    def save(self):
        if not (self.table and self.y.curselection()):
            return messagebox.showinfo("Nothing to save", "Plot something first.")
        name = "-".join(self.y.get(i) for i in self.y.curselection())
        path = filedialog.asksaveasfilename(
            initialfile=f"{name}.png", defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if path:
            try:
                self.figure.savefig(path, dpi=200)
            except (OSError, ValueError) as error:
                messagebox.showerror("Couldn't save the graph", str(error))


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()