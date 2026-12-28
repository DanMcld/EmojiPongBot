#!/usr/bin/env python3
"""Instagram emoji paddle game autoplayer (macOS + iPhone Mirroring).

Right Option (⌥) = start / stop        Esc = stop
"""
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

TOGGLE_KEY = 61        # macOS key code: Right Option.  (60 = Right Shift, 97 = F6)
STOP_KEY = 53          # Esc
RUNS = Path(__file__).resolve().parent / "runs"   # every game gets its own folder
WIDTH = 360            # frames are shrunk to this width for speed
THRESHOLD = 70         # how different from the background counts as an object
LOST_AFTER = 2.0       # seconds without a moving ball = game over
TEST = "--test" in sys.argv   # just sweep the paddle left and right
# settings the trainer is allowed to tune
DEFAULTS = {"aim": 0.0, "left": 0.0, "right": 0.0, "top": 0.0, "floor": 0.0,
            "spread": 0.6, "deadband": 6.0, "max_speed": 4000.0, "lead": 0.06}
FEATURES = ["bias", "dir_x", "dir_y", "step", "ball_x", "ball_y", "dx_x", "width", "predicted"]
tracker_width = WIDTH
# measured walls (left, right, top, floor) for screens laid out differently from
# the iPhone; android.py fills this in from its calibration
GEOMETRY = {}


_last = [0.0, 0.0]
_source = []


def mouse(kind, point):
    """A mouse event that looks as much like a real trackpad one as possible."""
    import Quartz
    kinds = {"move": Quartz.kCGEventMouseMoved, "down": Quartz.kCGEventLeftMouseDown,
             "drag": Quartz.kCGEventLeftMouseDragged, "up": Quartz.kCGEventLeftMouseUp}
    if not _source:
        _source.append(Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState))
    source = _source[0]
    event = Quartz.CGEventCreateMouseEvent(source, kinds[kind], point, Quartz.kCGMouseButtonLeft)
    if kind != "move":
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, 1)
    Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventDeltaX, round(point[0] - _last[0]))
    Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventDeltaY, round(point[1] - _last[1]))
    Quartz.CGEventSetFlags(event, 0)     # don't inherit the held Option key
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
    _last[:] = point


def key_down(code):
    import Quartz
    return Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateCombinedSessionState, code)


def request_permissions():
    import Quartz
    for name in ("ScreenCapture", "PostEvent", "ListenEvent"):
        check = getattr(Quartz, f"CGPreflight{name}Access", None)
        if check and not check():
            getattr(Quartz, f"CGRequest{name}Access")()
            print(f"Grant {name} permission in System Settings > Privacy & Security, "
                  "then quit and reopen Terminal.")


def press(point):
    """Click once to give iPhone Mirroring focus, then press and hold."""
    mouse("move", point)
    time.sleep(0.03)
    mouse("down", point)
    time.sleep(0.03)
    mouse("up", point)
    time.sleep(0.25)          # long enough not to count as a double-click
    mouse("down", point)
    time.sleep(0.08)


def click(point):
    mouse("move", point)
    time.sleep(0.05)
    mouse("down", point)
    time.sleep(0.08)
    mouse("up", point)


def glide(start, end, step=12, delay=0.004):
    """Drag in small steps; one big jump can be ignored."""
    n = max(1, int(abs(end[0] - start[0]) / step) + 1)
    for i in range(1, n + 1):
        mouse("drag", (start[0] + (end[0] - start[0]) * i / n, end[1]))
        time.sleep(delay)


def objects(frame):
    """Things that stand out from the background: [(x, y, w, h)]."""
    bg = np.median(frame[::6, ::6].reshape(-1, 3), axis=0)
    b, g, r = cv2.split(cv2.absdiff(frame, (*bg.tolist(), 0)))
    diff = cv2.max(cv2.max(b, g), r)
    mask = (diff > THRESHOLD).astype(np.uint8) * 255
    for edge in (0, -1):    # a line down the whole edge (seen in screen recordings)
        if np.count_nonzero(mask[:, edge]) > 0.95 * len(mask):
            mask[:, edge] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours]


def find_paddle(frame):
    """The wide flat bar near the bottom -> (x, y, w, h) or None."""
    H, W = frame.shape[:2]
    bars = [(x, y, w, h) for x, y, w, h in objects(frame)
            if H * 0.6 < y < H - h / 2 and w > 2.2 * h and W * 0.1 < w < W * 0.6]
    return max(bars, key=lambda b: b[2] * b[3], default=None)


def measure_paddle(frame, paddle, near_x, biggest):
    """(centre x, width) of the paddle right now (it shrinks), or None."""
    _, y, _, h = paddle
    top = max(y - 6, 0)
    W = frame.shape[1]
    best = None
    for x, _, w, bh in objects(frame[top:y + h + 6]):
        away = abs(x + w / 2 - near_x)
        if (abs(bh - h) <= 0.25 * h and 0.6 * h <= w <= biggest + 4
                and x > 0 and x + w < W and away < 90):
            if best is None or away < best[0]:
                best = (away, x + w / 2, w)
    return best[1:] if best else None


def find_screen(img):
    """The phone screen inside a rough selection -> (x, y, w, h) or None.

    The game has a plain background, so the screen is the big patch of that
    colour around the middle, edged by the phone's dark frame.
    """
    H, W = img.shape[:2]
    middle = img[H // 4:3 * H // 4, W // 4:3 * W // 4]
    bg = np.median(middle.reshape(-1, 3), axis=0)
    diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    mask = (diff < 30).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n < 2:
        return None
    x, y, w, h, area = stats[1 + int(np.argmax(stats[1:, 4]))]
    # must be phone-shaped and mostly filled, otherwise don't trust it
    if not (1.9 < h / w < 2.35 and area > 0.75 * w * h and w > 0.4 * W):
        return None
    return int(x), int(y), int(w), int(h)


class Follower:
    """Keeps the real paddle where we want it, even if it drifts from the mouse."""

    def __init__(self):
        self.bias = 0.0           # how far the mouse must be from the paddle
        self.wanted, self.since = None, 0.0
        self.spot, self.spot_since = None, 0.0

    def update(self, t, wanted, paddle_x, live):
        """live = the game visibly moved in this frame. The screen often repeats
        a frame, which makes a sliding paddle look as if it has stopped."""
        if self.wanted is None or abs(wanted - self.wanted) > 1:
            self.wanted, self.since, self.spot = wanted, t, None
        elif live and paddle_x is not None:
            if self.spot is None or abs(paddle_x - self.spot) >= 3:
                self.spot, self.spot_since = paddle_x, t
            elif (t - self.spot_since > 0.2 and t - self.since > 0.3
                  and abs(wanted - paddle_x) > 5):
                # it has had plenty of time, and is resting in the wrong place
                self.bias = float(np.clip(self.bias + wanted - paddle_x, -90, 90))
                self.since, self.spot = t, None
        return wanted + self.bias


def reflect(x, lo, hi):
    """Fold a straight-line x position back between two walls."""
    span = hi - lo
    if span <= 0:
        return (lo + hi) / 2
    x = (x - lo) % (2 * span)
    return lo + (x if x <= span else 2 * span - x)


def fold(v, lo, hi):
    """Bounce positions (an array) between lo and hi -> (positions, +1/-1 flips)."""
    span = hi - lo
    m = np.mod(v - lo, 2 * span)
    return lo + np.where(m <= span, m, 2 * span - m), np.where(m <= span, 1, -1)


class Tracker:
    """Predicts the landing spot by replaying the game one step at a time.

    Measured from real game logs: the ball moves a fixed distance on every step,
    at an angle that stays the same all game. On iPhone that was always 45
    degrees; on Android each game picks its own, so it is measured (`slope`,
    sideways per pixel up or down). The ball only turns round AFTER it has
    crossed a side wall or the ceiling, so it overshoots by anything up to one
    step, which is about 40 pixels when the game gets fast.
    """

    def __init__(self, width, height, paddle, params=None, model=None):
        self.W, self.H = width, height
        self.px, self.py, self.pw, self.ph = paddle
        k = width / 360
        self.p = dict(DEFAULTS, **(params or {}))
        self.model = model          # learned correction weights, or None
        self.features = None
        # Starting guesses. The screen lines up a few pixels differently from
        # run to run, so the walls are then learned from the ball (learn_walls).
        self.left, self.right = (24 + self.p["left"]) * k, width - (24.35 - self.p["right"]) * k
        # measured from real games; the floor is then corrected by watching bounces
        self.top, self.floor = height * 82 / 784 + self.p["top"], height * 688 / 784
        self.usual_floor = height * 688 / 784
        for wall in ("left", "right", "top", "floor"):
            if wall in GEOMETRY:
                setattr(self, wall, GEOMETRY[wall] + self.p[wall] * (-1 if wall == "right" else 1)
                        if wall != "floor" else GEOMETRY[wall])
        if "floor" in GEOMETRY:
            self.usual_floor = GEOMETRY["floor"]
        # for each wall: the furthest the ball has carried on from, and the
        # nearest it has turned back from (the left and top ones negated)
        self.start = {"left": -self.left, "right": self.right, "top": -self.top}
        self.went = dict.fromkeys(self.start, -np.inf)
        self.turned = dict.fromkeys(self.start, np.inf)
        self.steps = []             # recent distances moved down or up per step
        self.slope = 1.0            # sideways movement per pixel down or up
        self.moves = []             # recent (sideways, down or up) movements
        self.floors = []
        self.trail = []             # last four sightings
        self.widths = []
        self.previous = []          # object centres in the last frame
        self.ball = None            # (t, x, y) last accepted sighting
        self.radius = None
        self.dir = None             # (+1 or -1, +1 or -1); +1 = right / down
        self.last_seen = None
        self.target = self.px + self.pw / 2

    def find_ball(self, frame, t):
        found = []
        for x, y, w, h in objects(frame):
            squareish = 0.6 < w / h < 1.6 and self.W * 0.05 < w < self.W * 0.3
            centre, r = x + w / 2, max(w, h) / 2
            # hanging off the left or right edge: work out where its middle is
            r0 = self.radius
            if r0 and (x <= 1 or x + w >= self.W - 1) and abs(h - 2 * r0) < 0.3 * r0 and w >= 5:
                squareish, r = True, r0
                centre = x + w - r0 if x <= 1 else x + r0
            # not the paddle's row: a shrunken paddle looks just like a ball
            if squareish and y + h / 2 < self.py:
                found.append((centre, y + h / 2, r))
        previous, self.previous = self.previous, found
        # Only things that moved: score text and pictures stay put.
        moved = [c for c in found if previous and
                 min(np.hypot(c[0] - a, c[1] - b) for a, b, _ in previous) > 1.0]
        if self.ball and t - self.ball[0] < 0.4:
            lt, lx, ly = self.ball
            reach = 150 + 8000 * (t - lt)
            moved = [c for c in moved if np.hypot(c[0] - lx, c[1] - ly) < reach
                     and abs(c[2] - self.radius) < 0.35 * self.radius]
            return min(moved, key=lambda c: np.hypot(c[0] - lx, c[1] - ly), default=None)
        self.dir = None                             # lost it: start afresh
        return max(moved, key=lambda c: c[2], default=None)

    def direction(self, x0, y0, x1, y1, dt):
        """Which way is it heading now? Try all four ways from the last sighting,
        including any bounces on the way, and keep the one that fits best."""
        d = np.arange(2.0, 100 + 3500 * dt, 2.0)
        best = None
        for sx in (1, -1):
            for sy in (1, -1):
                xs, fx = fold(x0 + sx * d * self.slope, self.left, self.right)
                ys, fy = fold(y0 + sy * d, self.top, self.floor)
                score = np.hypot(xs - x1, ys - y1) + 0.01 * d    # prefer short routes
                i = int(np.argmin(score))
                cost = score[i]
                if self.dir and (sx, sy) != self.dir:
                    cost += 4                           # prefer no change
                if best is None or cost < best[0]:
                    best = (cost, (int(sx * fx[i]), int(sy * fy[i])))
        return best[1]

    def resize_paddle(self, width):
        self.widths = (self.widths + [width])[-5:]
        self.pw = min(self.pw, float(np.median(self.widths)))

    def learn_floor(self):
        """With two sightings falling and then two rising, the bounce is exact."""
        if len(self.trail) < 4:
            return
        (xa, ya), (xb, yb), (xc, yc), (xd, yd) = self.trail
        falling = yb - ya > 4 and abs((yb - ya) * self.slope - abs(xb - xa)) < 3
        rising = yc - yd > 4 and abs((yc - yd) * self.slope - abs(xd - xc)) < 3
        same_way = (xb - xa) * (xc - xb) > 0 and (xc - xb) * (xd - xc) > 0
        if falling and rising and same_way:
            seen = (yb + yc + abs(xc - xb) / self.slope) / 2
            if self.usual_floor - 12 < seen < self.usual_floor + 8:
                self.floors = (self.floors + [seen])[-9:]
                self.floor = float(np.median(self.floors))

    def note(self, wall, value, turned):
        """One piece of evidence about a wall; then move the wall to suit it."""
        k = self.W / 360
        if abs(value - self.start[wall]) > 3.5 * k:         # nowhere near it
            return
        if turned:
            self.turned[wall] = min(self.turned[wall], value)
        else:
            self.went[wall] = max(self.went[wall], value)
        went, back = self.went[wall], self.turned[wall]
        if went == -np.inf:
            line = min(self.start[wall], back - 0.5)
        elif back < np.inf:     # pinned from both sides: split the difference
            line = (went + back) / 2
        else:
            line = max(self.start[wall], went + 0.3)
        setattr(self, wall, float(line if wall == "right" else -line))

    def learn_walls(self):
        """A ball that carries on from x proves the wall is beyond x; one that
        turns back proves it has crossed. Only clean, whole steps count."""
        step = self.step()
        if len(self.trail) < 2 or not step or step < 8:
            return
        (xa, ya), (xb, yb) = self.trail[-2:]
        whole = lambda d, n=1: abs(abs(d) - n * step) < 1.6 * n     # up or down
        side = lambda d, n=1: abs(abs(d) - n * step * self.slope) < 1.6 * n
        low = min(ya, yb) > self.H * 0.12   # clear of the notch, which distorts
        if side(xb - xa) and whole(yb - ya):
            if low:
                self.note(*(("right", xa) if xb > xa else ("left", -xa)), False)
            if yb < ya:
                self.note("top", -ya, False)
        elif abs(xb - xa) < 1 and whole(yb - ya, 2) and low:
            # went off the side of the screen and came back
            self.note(*(("right", xa) if xa > self.W / 2 else ("left", -xa)), False)
        elif abs(yb - ya) < 1 and side(xb - xa, 2) and ya < self.H / 2:
            self.note("top", -ya, False)
        if len(self.trail) < 3:
            return
        xo, yo = self.trail[-3]
        if not (side(xa - xo) and side(xb - xa) and whole(ya - yo) and whole(yb - ya)):
            return
        if (xa - xo) * (xb - xa) < 0 and (ya - yo) * (yb - ya) > 0 and low:
            self.note(*(("right", xa) if xa > xo else ("left", -xa)), True)
        if (ya - yo) * (yb - ya) < 0 and ya < yo and (xa - xo) * (xb - xa) > 0:
            self.note("top", -ya, True)

    def turn(self, x, y, sx, sy):
        """The game's rule: past a line, head back the other way."""
        if x < self.left:
            sx = 1
        elif x > self.right:
            sx = -1
        if y < self.top:
            sy = 1
        return sx, sy

    def measure_slope(self, dx, dy):
        """The angle, from the movements that agree with each other (a move with
        a bounce in the middle doesn't)."""
        if abs(dy) <= 3 or not 0.4 < abs(dx / dy) < 2.2:
            return
        self.moves = (self.moves + [(abs(dx), abs(dy))])[-40:]
        middle = np.median([a / b for a, b in self.moves])
        near = [(a, b) for a, b in self.moves if abs(a / b - middle) <= 0.08 * middle]
        if len(near) >= 3:
            self.slope = float(sum(a for a, _ in near) / sum(b for _, b in near))

    def follow(self, x, y):
        """Run the game's rule on from the last sighting until it gets here, and
        give the direction it is then heading (None if it never does). When the
        ball is fast it can bounce twice between frames and land where a
        straight move would have, so the two points alone can mislead."""
        step = self.step()
        if not step or step < 12 or not self.dir:
            return None
        (_, bx, by), (sx, sy) = self.ball, self.dir
        low = self.floor + self.p["floor"] - step / 2
        for n in range(1, 17):
            sx, sy = self.turn(bx, by, sx, sy)
            if sy > 0 and by >= low:
                sy = -1                             # off the paddle
            bx, by = bx + sx * step * self.slope, by + sy * step
            if np.hypot(bx - x, by - y) <= 4 + 0.6 * n:
                return self.turn(x, y, sx, -1 if sy > 0 and y >= low else sy)
        return None

    def measure(self, x, y, dt):
        """Note the step size, and give the direction if this was a plain move."""
        if not self.ball:
            return None
        dx, dy = x - self.ball[1], y - self.ball[2]
        self.measure_slope(dx, dy)
        if abs(abs(dx) - self.slope * abs(dy)) > 2.5 or abs(dy) <= 3:
            return None                             # bounced somewhere between
        if dt < 0.03:
            self.steps = (self.steps + [abs(dy)])[-6:]
        return self.turn(x, y, 1 if dx > 0 else -1, 1 if dy > 0 else -1)

    def step(self):
        if len(self.steps) < 3:
            return None
        middle = np.median(self.steps)
        near = [v for v in self.steps if abs(v - middle) <= 1.6]
        return float(np.mean(near)) if near else float(middle)

    def play_forward(self, x, y, sx, sy, step, left, right, top):
        """Where the ball is on the step where it meets the paddle.

        The paddle bounce always leaves the ball level with the paddle, and it
        retraces the same heights on the way down, so contact is the step that
        lands on the floor line. One step lower is already a miss.
        """
        for _ in range(2000):
            if sy > 0 and y >= self.floor + self.p["floor"] - step / 2:
                break
            if x < left:
                sx = 1
            elif x > right:
                sx = -1
            if y < top:
                sy = 1
            x, y = x + sx * step * self.slope, y + sy * step
        return x

    def safest(self, x, y, sx, sy, step):
        """A pixel either way can decide whether a bounce happens this step or
        the next, which moves the landing spot a lot. Try the close calls and
        put the paddle where it catches as many of them as possible."""
        # The ball keeps speeding up, so an average of past steps runs a little
        # low: by about 0.06 pixels in the Android logs. Adding more than that
        # tips close calls the wrong way. (An older learner.json may hold more.)
        if step > 25:
            step += min(self.p["lead"], 0.06)
        outcomes = []                               # (landing x, how likely)
        # ball and wall are each only known to about half a pixel
        spread = max(self.p["spread"], 0.6)
        # Seen right on a side wall after moving towards it: it may not have
        # turned yet, whatever direction was read, so let the walls below decide.
        doubt = set()
        if len(self.trail) > 1:
            moved = x - self.trail[-2][0]
            if moved > 0 and abs(x - self.right) < spread:
                sx = 1
                doubt.add("right")
            elif moved < 0 and abs(x - self.left) < spread:
                sx = -1
                doubt.add("left")

        def close(wall):
            """The wall, and a little either side if nothing rules it out."""
            line = getattr(self, wall) * (1 if wall == "right" else -1)
            tries = [(line, 4)]
            for other in (line - spread, line + spread):
                if wall in doubt or self.went[wall] - 0.5 <= other < self.turned[wall] + 0.5:
                    tries.append((other, 1))
            return [(v if wall == "right" else -v, w) for v, w in tries]

        for left, wl in close("left"):
            for right, wr in close("right"):
                for top, wt in close("top"):
                    landing = self.play_forward(x, y, sx, sy, step, left, right, top)
                    outcomes.append((landing, wl * wr * wt))
        likely = outcomes[0][0]
        half, reach = self.pw / 2, self.pw / 2 + (self.radius or 23) - 8
        spots = [likely] + [(a + b) / 2 for a, _ in outcomes for b, _ in outcomes]
        spots = [min(max(v, half), self.W - half) for v in spots]

        def worth(spot):
            caught = sum(w for land, w in outcomes if abs(land - spot) <= reach)
            return caught, -abs(spot - likely)      # ties: stay near the likeliest

        return max(set(spots), key=worth)

    def predict(self):
        """x where the ball will next reach the paddle."""
        _, x, y = self.ball
        sx, sy = self.dir
        step = self.step()
        if step and step > 4:                       # play it forward step by step
            return self.safest(x, y, sx, sy, step)
        if sy > 0:
            distance = max(self.floor - y, 0)
        else:                                       # up to the top, then down
            distance = max(y - self.top, 0) + self.floor - self.top
        return reflect(x + sx * distance * self.slope, self.left, self.right)

    def update(self, frame, t):
        self.features = None
        found = self.find_ball(frame, t)
        if not found:
            return self.target
        x, y, r = found
        self.radius = r if self.radius is None or not self.dir else 0.9 * self.radius + 0.1 * r
        self.last_seen = t
        if self.ball and t - self.ball[0] < 0.4:
            dt = t - self.ball[0]
            plain = self.measure(x, y, dt)          # also notes step and angle
            self.dir = self.follow(x, y) or plain or self.direction(*self.ball[1:], x, y, dt)
        if not self.ball or t - self.ball[0] >= 0.4:
            self.trail = []
        self.ball = (t, x, y)
        self.trail = (self.trail + [(x, y)])[-4:]
        self.learn_floor()
        self.learn_walls()
        if self.dir:
            half = self.pw / 2
            physics = self.predict()
            sx, sy = self.dir
            self.features = (1.0, sx, sy, (self.step() or 0) / 55, x / self.W, y / self.H,
                             sx * x / self.W, self.pw / self.W, physics / self.W)
            if self.model is not None:
                physics += float(np.clip(np.dot(self.model, self.features), -20, 20))
            goal = float(np.clip(physics, half, self.W - half))
            if abs(goal - self.target) > self.p["deadband"]:        # ignore tiny wobbles
                self.target = goal
        half = self.pw / 2
        self.target = float(np.clip(self.target, half, self.W - half))
        return self.target


def find_play_again(img):
    """Centre of the game-over screen's wide button -> (x, y) or None.

    iPhone shows a black button with a white label, Android the reverse."""
    H, W = img.shape[:2]
    darkest = img[:, :, :3].max(axis=2)
    lightest = img[:, :, :3].min(axis=2)
    for button, label in ((darkest < 45, lightest > 110), (lightest > 225, darkest < 110)):
        n, _, stats, _ = cv2.connectedComponentsWithStats(button.astype(np.uint8), connectivity=8)
        for x, y, w, h, area in stats[1:n]:
            if (w > 0.55 * W and 4.5 < w / h < 9.5 and area > 0.75 * w * h
                    and 0.68 * H < y + h / 2 < H - h / 2):
                if 0.008 < label[y:y + h, x:x + w].mean() < 0.2:
                    return int(x + w / 2), int(y + h / 2)
    return None


class Landings:
    """Watches each time the ball comes down to the paddle. This is the reward
    signal (hit or not, and how centred) and the training data for the model."""

    def __init__(self):
        self.hits, self.centring, self.samples = 0, [], []
        self.fall, self.pending, self.times = None, [], []
        self.step = 12
        self.contacts = []          # where it landed each time (None = unsure)

    def where(self, tracker):
        """Where the ball seen on the way down meets the paddle, if that's certain.
        Follows the game's rule: it turns only after crossing a wall."""
        _, x, y, dx, _ = self.fall
        steps = max(int(round((tracker.floor - y) / self.step)), 0)
        for i in range(steps):
            # too close to a wall to say which way it went, unless it's one step
            if steps > 1 and min(abs(x - tracker.left), abs(x - tracker.right)) < 1.5:
                return None
            if x < tracker.left:
                dx = 1
            elif x > tracker.right:
                dx = -1
            x += dx * self.step * tracker.slope
        return float(np.clip(x, 0, tracker_width))

    def update(self, t, tracker, finger):
        if not tracker.ball or tracker.ball[0] != t or not tracker.dir:
            return
        _, x, y = tracker.ball
        dx, dy = tracker.dir
        step = self.step = max(tracker.step() or 0, 12)
        if dy > 0:
            if y > tracker.floor - max(3 * step, 100):
                self.fall = (t, x, y, dx, finger)
            elif tracker.features is not None:
                self.pending.append(tracker.features)
            return
        if tracker.features is not None and not self.fall:
            self.pending.append(tracker.features)
        if self.fall and t - self.fall[0] < 0.5 and y > tracker.floor - max(6 * step, 220):
            at = self.fall[4]
            actual = self.where(tracker)
            reach = tracker.pw / 2 + (tracker.radius or 23)
            self.hits += 1
            self.times.append(t)
            self.contacts.append(actual)
            if actual is None:
                self.pending, self.fall = [], None
            else:
                self.centring.append(1 - min(abs(at - actual) / reach, 1))
                self.close(actual)

    def close(self, actual):
        """Label every prediction made on the way down with where it really landed."""
        self.samples += [(*f, actual - f[-1] * tracker_width) for f in self.pending]
        self.pending, self.fall = [], None

    def snapshot(self):
        """A copy that later sightings can't change."""
        twin = Landings()
        twin.__dict__.update({k: list(v) if isinstance(v, list) else v
                              for k, v in vars(self).items()})
        return twin

    def missed(self, tracker):
        if self.fall:                       # it came down and never went back up
            actual = self.where(tracker)
            self.contacts.append(actual)
            if actual is None:
                self.pending, self.fall = [], None
            else:
                self.close(actual)


def play_game(capture, region, size, stop, out, params=None, model=None):
    """Play one game, write everything about it into the folder `out`, and
    return a summary."""
    p = dict(DEFAULTS, **(params or {}))
    left, top, w, h = region
    k = w / size[0]                     # screen points per frame pixel
    out.mkdir(parents=True, exist_ok=False)
    frame = capture()
    paddle = find_paddle(frame)
    result = {"hits": 0, "seconds": 0.0, "centring": 0.0, "stalled": False, "ended": "no_paddle"}
    if not paddle:
        cv2.imwrite(str(out / "last.png"), frame)
        return result
    tracker = Tracker(size[0], size[1], paddle, p, model)
    y = top + (paddle[1] + paddle[3] / 2) * k
    pos = (left + tracker.target * k, y)
    log = ["time,ball_x,ball_y,dir_x,dir_y,target,finger,paddle_x,grab_ms,detect_ms,"
           "paddle_width,floor,mouse,radius,region,step,hits,new_frame"]
    landings, follower = Landings(), Follower()
    film, miss_film = deque(maxlen=60), []
    finger, frames = tracker.target, 0
    stalls = []                         # when the picture froze during play
    missed_at = None                    # what we knew when the ball dropped out
    before = start = fresh = time.monotonic()
    result["ended"] = "stopped"
    try:
        press(pos)                      # grab the paddle and hold it
        tracker.last_seen = before = start = fresh = time.monotonic()
        while not stop.is_set():
            asked = time.monotonic()
            previous, frame = frame, capture()
            now = time.monotonic()
            new = frame is not previous
            if new:
                if now - fresh > 0.25:
                    stalls.append(now - start)
                fresh = now
            frames += 1
            if frames % 4 == 0 and find_play_again(frame):
                result["ended"] = "gameover"
                break
            measured = measure_paddle(frame, paddle, finger, tracker.pw)
            if measured:
                tracker.resize_paddle(measured[1])
            gone = (new and tracker.ball is not None and
                    (tracker.ball[2] > tracker.floor - 30 or (tracker.dir or (0, 0))[1] > 0))
            last = tracker.last_seen
            target = tracker.update(frame, now) if new else tracker.target
            # nothing seen for a while after the ball was right at the bottom
            if gone and now - last > 0.35 and (missed_at is None or now - missed_at[0] > 6):
                missed_at = (now, landings.snapshot(), len(log), list(film))
            target = float(np.clip(target + p["aim"], tracker.pw / 2, size[0] - tracker.pw / 2))
            detected = time.monotonic()
            limit = p["max_speed"] * min(now - before, 0.05)
            before = now
            move = float(np.clip(target - finger, -limit, limit))
            if abs(move) >= 0.5:
                finger += move
            aim = follower.update(now, finger, measured[0] if measured else None,
                                  new and tracker.last_seen == now)
            end = (left + aim * k, y)
            if abs(end[0] - pos[0]) >= 0.5:
                glide(pos, end, step=40, delay=0.001)
                pos = end
            landings.update(now, tracker, measured[0] if measured else finger)
            film.append((now - start, frame, finger))
            if tracker.ball and tracker.ball[0] == now and tracker.ball[2] > tracker.floor + 8:
                miss_film = list(film)  # the last one of these is the real miss
            bx, by = tracker.ball[1:] if tracker.ball else (-1, -1)
            dx, dy = tracker.dir or (0, 0)
            log.append(f"{now - start:.3f},{bx:.1f},{by:.1f},{dx},{dy},{target:.0f},"
                       f"{finger:.0f},{measured[0] if measured else -1:.0f},"
                       f"{(now - asked) * 1000:.0f},{(detected - now) * 1000:.0f},"
                       f"{tracker.pw:.0f},{tracker.floor:.0f},{aim:.0f},"
                       f"{tracker.radius or 0:.0f},{w}x{h},{tracker.step() or 0:.1f},"
                       f"{landings.hits},{int(new)}")
            # allow longer for the first serve
            if now - tracker.last_seen > (LOST_AFTER if tracker.ball else 3 * LOST_AFTER):
                result["ended"] = "lost"
                break
            time.sleep(0.004)
    finally:
        try:
            mouse("up", pos)
        except OSError as error:        # phone unplugged: still save the game
            print(f"Couldn't lift the finger: {error}")
        # Play again shows up a few seconds after a miss. Drop whatever was
        # "seen" in between: it was the game-over animation, not the ball.
        if (missed_at and result["ended"] in ("gameover", "lost")
                and time.monotonic() - missed_at[0] < 6):
            _, landings, rows_kept, miss_film = missed_at
            del log[rows_kept:]
        landings.missed(tracker)
        end_t = (landings.times[-1] - start) if landings.times else 0.0
        result.update(
            hits=landings.hits, seconds=round(time.monotonic() - start, 1),
            centring=round(float(np.mean(landings.centring)) if landings.centring else 0.0, 3),
            # a frozen picture around the last hit means the miss wasn't our fault
            stalled=any(s > end_t - 1.0 for s in stalls))
        (out / "log.csv").write_text("\n".join(log))
        rows = [",".join(FEATURES + ["residual"])]
        rows += [",".join(f"{v:.4f}" for v in s) for s in landings.samples]
        (out / "bounces.csv").write_text("\n".join(rows))
        save_film(miss_film or list(film), out / "miss.png")
        cv2.imwrite(str(out / "last.png"), frame)
    return result


def prepare(box, stop):
    """Get from wherever we are to a fresh game, pressing 'Play again' if needed,
    and line the capture up with the phone screen -> region, or None."""
    import mss
    left, top, w, h = box
    deadline = time.monotonic() + 20
    with mss.mss() as sct:
        while time.monotonic() < deadline and not stop.is_set():
            img = np.array(sct.grab({"left": left, "top": top, "width": w, "height": h}))[:, :, :3]
            unit = w / img.shape[1]             # points per pixel
            button = find_play_again(img)
            if button:
                click((left + button[0] * unit, top + button[1] * unit))
                time.sleep(1.5)
                continue
            found = find_screen(img)
            if found:
                fx, fy, fw, fh = found      # only a real game screen has the paddle
                crop = img[fy:fy + fh, fx:fx + fw]
                found = found if find_paddle(cv2.resize(
                    crop, (WIDTH, round(fh * WIDTH / fw)), interpolation=cv2.INTER_AREA)) else None
            if found:
                x, y, fw, fh = (v * unit for v in found)
                return round(left + x), round(top + y), round(fw), round(fh)
            time.sleep(0.5)
    return None


@contextmanager
def capturing(region):
    """-> (capture function, frame size) for a screen region."""
    import mss
    left, top, w, h = region
    size = (WIDTH, round(h * WIDTH / w))
    box = {"left": left, "top": top, "width": w, "height": h}
    with mss.mss() as sct:
        stream = None
        try:
            from fastcapture import StreamCapture
            stream = StreamCapture(region, size)
            capture = stream.grab
        except Exception as error:
            print(f"Fast capture unavailable, using slow screenshots: {error!r}")

            def capture():
                return cv2.resize(np.array(sct.grab(box))[:, :, :3], size,
                                  interpolation=cv2.INTER_AREA)
        try:
            yield capture, size
        finally:
            if stream:
                stream.close()


def save_film(film, path):
    """Twelve frames leading up to a miss, side by side. Green = where we aimed."""
    shots = []
    for t, frame, finger in list(film)[::-4][:12][::-1]:
        img = frame.copy()
        cv2.line(img, (int(finger), img.shape[0] - 40), (int(finger), img.shape[0]),
                 (0, 200, 0), 2)
        cv2.putText(img, f"{t:.2f}", (10, img.shape[0] // 2), 0, 1, (0, 0, 0), 2)
        shots.append(cv2.copyMakeBorder(img, 0, 0, 0, 4, cv2.BORDER_CONSTANT))
    if shots:
        rows = [np.hstack(shots[i:i + 6]) for i in range(0, len(shots), 6)]
        width = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT)
                for r in rows]
        cv2.imwrite(str(path), np.vstack(rows))


class App:
    def __init__(self):
        import tkinter as tk
        self.tk = tk
        self.region = None
        self.worker = None
        self.stop = threading.Event()
        self.message = ""
        self.keys = {TOGGLE_KEY: False, STOP_KEY: False}
        self.root = root = tk.Tk()
        root.title("Emoji Pong")
        root.attributes("-topmost", True)
        root.geometry("+20+60")
        tk.Button(root, text="Select game screen", command=self.select).pack(padx=10, pady=6)
        tk.Button(root, text="Start / Stop (right ⌥)", command=self.toggle).pack(padx=10)
        self.status = tk.Label(root, text="Select the phone screen.", wraplength=300)
        self.status.pack(padx=10, pady=8)

    def select(self):
        self.stop.set()
        self.root.withdraw()
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.geometry(f"{top.winfo_screenwidth()}x{top.winfo_screenheight()}+0+0")
        top.attributes("-alpha", 0.35)
        top.attributes("-topmost", True)
        canvas = tk.Canvas(top, bg="black", cursor="crosshair", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        canvas.create_text(top.winfo_screenwidth() // 2, 80, fill="white", font=("Helvetica", 22),
                           text="Drag a box around the phone screen (rough is fine)")
        start = []

        def press(e):
            start[:] = [e.x_root, e.y_root, e.x, e.y]

        def move(e):
            if start:
                canvas.delete("box")
                canvas.create_rectangle(start[2], start[3], e.x, e.y,
                                        outline="red", width=2, tags="box")

        def release(e):
            if not start:
                return
            x, y = min(start[0], e.x_root), min(start[1], e.y_root)
            w, h = abs(e.x_root - start[0]), abs(e.y_root - start[1])
            top.destroy()
            self.root.deiconify()
            if w > 100 and h > 200:
                self.region = (x, y, w, h)
                self.message = "Ready. Open the game, then press right ⌥."

        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<ButtonRelease-1>", release)
        top.lift()
        top.focus_force()

    def toggle(self):
        if self.worker and self.worker.is_alive():
            self.stop.set()
        elif self.region:
            self.stop.clear()
            self.worker = threading.Thread(target=self.play, daemon=True)
            self.worker.start()
        else:
            self.message = "Select the game screen first."

    def play(self):
        region = prepare(self.region, self.stop)
        if not region:
            self.message = "Can't line up with the game. Is it open and fully selected?"
            return
        with capturing(region) as (capture, size):
            if TEST:
                self.sweep(capture, region, size)
                return
            self.message = "Playing..."
            out = RUNS / time.strftime("manual-%Y%m%d-%H%M%S")
            result = play_game(capture, region, size, self.stop, out)
            self.message = f"{result['ended']}: {result['hits']} hits. Logs in runs/{out.name}"

    def sweep(self, capture, region, size):
        left, top, w, h = region
        paddle = find_paddle(capture())
        if not paddle:
            self.message = "Can't see the paddle. Is the game open?"
            return
        y = top + (paddle[1] + paddle[3] / 2) * w / size[0]
        pos = (left + w / 2, y)
        press(pos)
        for dx in (-w * 0.3, w * 0.3, 0):
            end = (left + w / 2 + dx, y)
            glide(pos, end, step=6, delay=0.015)
            pos = end
            time.sleep(0.3)
        mouse("up", pos)
        self.message = "Test done. Did the paddle go left, right, then centre?"

    def poll(self):
        for code, action in ((TOGGLE_KEY, self.toggle), (STOP_KEY, self.stop.set)):
            down = bool(key_down(code))
            was, self.keys[code] = self.keys[code], down
            if down and not was:
                action()
        if self.message:
            self.status.config(text=self.message)
        self.root.after(30, self.poll)

    def run(self):
        self.root.after(30, self.poll)
        self.root.after(400, self.select)
        self.root.mainloop()
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=1)


if __name__ == "__main__":
    request_permissions()
    App().run()