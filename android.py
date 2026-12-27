#!/usr/bin/env python3
"""Play on an Android phone over USB, without touching the Mac's mouse.

    python3 android.py --calibrate   YOU play one game by hand; it measures the walls
    python3 android.py --test        check that swipes move the paddle
    python3 android.py               train (play, learn, Play again, repeat)
    python3 android.py --best        repeat with the best settings, no learning
    python3 android.py --report      progress

Ctrl+C stops. The screen is read and touched with scrcpy's small server program,
which runs on the phone only while this does.
"""
import hashlib
import json
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

import emojipong as pong
import train

HERE = Path(__file__).resolve().parent
SETTINGS = HERE / "android.json"
RUNS = HERE / "runs_android"        # kept apart: an iPhone's lessons don't carry over
VERSION = "4.1"
SERVER = HERE / "scrcpy-server.jar"
SERVER_URL = f"https://github.com/Genymobile/scrcpy/releases/download/v{VERSION}/scrcpy-server-v{VERSION}"
SERVER_SHA256 = "deacb991ed2509715160ffdc7907e47b4160eb30d1566217e9047fd5b8850cae"
PORT = 27183
CONFIG_PACKET = 1 << 62


def fetch_server():
    if not SERVER.exists():
        print("Downloading the scrcpy server...")
        data = urllib.request.urlopen(SERVER_URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != SERVER_SHA256:
            sys.exit("The download doesn't match its checksum; not using it.")
        SERVER.write_bytes(data)


def read_exactly(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("the phone closed the connection")
        data += chunk
    return data


class Phone:
    def __init__(self):
        fetch_server()

        def adb(*args):
            subprocess.run(["adb", *args], check=True, stdout=subprocess.DEVNULL)
        adb("push", str(SERVER), "/data/local/tmp/scrcpy-server.jar")
        adb("forward", f"tcp:{PORT}", "localabstract:scrcpy")
        self.server = subprocess.Popen(
            ["adb", "shell", "CLASSPATH=/data/local/tmp/scrcpy-server.jar", "app_process", "/",
             "com.genymobile.scrcpy.Server", VERSION, "tunnel_forward=true", "audio=false",
             "control=true", "max_size=1600", "max_fps=60", "stay_awake=true",
             "clipboard_autosync=false", "send_device_meta=false", "send_stream_meta=false",
             "send_dummy_byte=true", "send_frame_meta=true"], start_new_session=True)
        self.connect()

    def connect(self):
        for _ in range(50):                 # the server takes a moment to start
            try:
                self.video = socket.create_connection(("127.0.0.1", PORT), timeout=10)
                if self.video.recv(1):
                    break
                self.video.close()
            except OSError:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("Couldn't reach the phone. Is it unlocked and listed by 'adb devices'?")
        self.video.settimeout(None)         # a still screen sends nothing for a while
        self.control = socket.create_connection(("127.0.0.1", PORT), timeout=10)
        self.control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.ready = threading.Condition()
        self.frame, self.count, self.seen = None, 0, 0
        self.screen, self.error = None, None
        threading.Thread(target=self.receive, daemon=True).start()
        if self.grab(timeout=8) is None:
            raise RuntimeError(f"No picture from the phone. {self.error or ''}")

    def receive(self):
        import av
        decoder = av.CodecContext.create("h264", "r")
        decoder.thread_count = 1            # more threads would delay frames
        config = b""
        try:
            while True:
                stamp, length = struct.unpack(">QI", read_exactly(self.video, 12))
                data = read_exactly(self.video, length)
                if stamp & CONFIG_PACKET:
                    config = data
                    continue
                for picture in decoder.decode(av.Packet(config + data)):
                    full = picture.to_ndarray(format="bgr24")
                    h, w = full.shape[:2]
                    size = (pong.WIDTH, round(h * pong.WIDTH / w))
                    small = cv2.resize(full, size, interpolation=cv2.INTER_AREA)
                    with self.ready:
                        self.screen, self.frame = (w, h), small
                        self.count += 1
                        self.ready.notify_all()
                config = b""
        except Exception as error:
            self.error = error

    def grab(self, timeout=0.1):
        """Wait for a frame newer than the last one (or give back the last one)."""
        with self.ready:
            self.ready.wait_for(lambda: self.count != self.seen, timeout)
            if self.error:
                raise RuntimeError(f"Lost the phone: {self.error}")
            self.seen = self.count
            return self.frame

    def touch(self, kind, point):
        """Stands in for emojipong.mouse. Points are in video pixels."""
        action = {"down": 0, "up": 1, "drag": 2}.get(kind)
        if action is None:                  # a finger has no "hover"
            return
        x, y = (int(round(v)) for v in point)
        self.control.sendall(struct.pack(
            ">BBqiiHHHII", 2, action, 0, x, y, *self.screen,
            0 if kind == "up" else 0xFFFF, 0, 0))

    def close(self):
        self.control.close()
        self.video.close()
        self.server.terminate()
        subprocess.run(["adb", "forward", "--remove", f"tcp:{PORT}"], check=False)


def connect_up(phone):
    """Point the game code at the phone instead of the Mac's screen and mouse."""
    def prepare(_, stop):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not stop.is_set():
            frame = phone.grab(timeout=0.5)
            w, h = phone.screen
            button = pong.find_play_again(frame)
            if button:
                pong.click((button[0] * w / pong.WIDTH, button[1] * w / pong.WIDTH))
                time.sleep(1.5)
            elif pong.find_paddle(frame):
                return 0, 0, w, h
            else:
                time.sleep(0.3)
        return None

    @contextmanager
    def capturing(region):
        yield phone.grab, (pong.WIDTH, phone.frame.shape[0])

    pong.mouse, pong.prepare, pong.capturing = phone.touch, prepare, capturing


def measure_walls(path):
    """[(x, y)] ball sightings, one per new frame -> where the walls and floor are.

    The ball turns just AFTER crossing a line, by no more than one step. So each
    turn says the line is somewhere in a short range, and the line is where the
    most ranges overlap."""
    ranges = {"left": [], "right": [], "top": []}
    floors = []
    for i in range(2, len(path) - 1):
        (xa, ya), (xb, yb), (xc, yc), (xd, yd) = path[i - 2:i + 2]
        before, after = (xb - xa, yb - ya), (xd - xc, yd - yc)
        step = abs(before[1])
        clean = all(abs(abs(dx) - abs(dy)) < 2.5 and 3 < abs(dy) < 60 for dx, dy in (before, after))
        if not clean or abs(step - abs(after[1])) > 2.5:
            continue
        # for wall turns, b and c must be neighbouring steps or the extreme was missed
        neighbours = abs(abs(xc - xb) - step) < 2.5 and abs(abs(yc - yb) - step) < 2.5
        if before[1] > 0 > after[1] and before[0] * after[0] > 0:
            floors.append((yb + yc + abs(xc - xb)) / 2)
        elif neighbours and before[0] > 0 > after[0]:
            turn = max(xb, xc)
            ranges["right"].append((turn - step, turn))
        elif neighbours and before[0] < 0 < after[0]:
            turn = min(xb, xc)
            ranges["left"].append((turn, turn + step))
    # The ceiling turn is often hidden or distorted, because the ball passes over
    # the status bar. So skip the bad points and join the last clean move going
    # up to the first clean move coming down: the turn is where the lines meet.
    rising = None                           # (index, x, y, dx, dy) where it ends
    for i in range(1, len(path)):
        (xa, ya), (xb, yb) = path[i - 1], path[i]
        dx, dy = xb - xa, yb - ya
        if abs(abs(dx) - abs(dy)) >= 2.5 or not 3 < abs(dy) < 60:
            continue
        if dy < 0:
            rising = (i, xb, yb, dx, dy)
        elif rising:
            j, x, y, rx, ry = rising
            rising = None
            step, gap = min(abs(ry), dy), (xa - x) * (1 if rx > 0 else -1)   # one frame may be missing
            if (rx * dx > 0 and i - j < 20 and -1 < gap < 10 * step):
                turn = (y + ya - gap) / 2
                ranges["top"].append((turn, turn + step))
    counts = {**{k: len(v) for k, v in ranges.items()}, "floor": len(floors)}
    print("Bounces measured:", counts)
    if min(counts.values()) < 3:
        return None

    def overlap(found):
        low, high = np.array(found).T
        grid = np.arange(low.min(), high.max() + 0.25, 0.25)
        cover = ((grid[:, None] >= low - 0.5) & (grid[:, None] <= high + 0.5)).sum(axis=1)
        return round(float(np.median(grid[cover == cover.max()])), 1)

    walls = {k: overlap(v) for k, v in ranges.items()}
    walls["floor"] = round(float(np.median(floors)), 1)
    return walls


def calibrate(phone, stop):
    print("Open the game and play it yourself for as long as you can (30+ seconds).")
    path, previous, tracker, last_ball = [], None, None, time.monotonic()
    while not stop.is_set():
        frame = phone.grab(timeout=0.2)
        now = time.monotonic()
        if tracker and pong.find_play_again(frame):
            print("Game over screen recognised: Play again will work.")
            break
        if tracker is None:
            paddle = pong.find_paddle(frame)
            if paddle:
                tracker = pong.Tracker(pong.WIDTH, frame.shape[0], paddle)
                last_ball = now
            continue
        if frame is previous:
            continue
        previous = frame
        ball = tracker.find_ball(frame, now)
        if ball:
            x, y, r = ball
            # A fresh sighting sets the size. Otherwise something seen first, such as
            # game-over confetti, would make the real ball look the wrong size.
            if tracker.radius is None or not tracker.ball or now - tracker.ball[0] >= 0.4:
                tracker.radius = r
            tracker.ball, last_ball = (now, x, y), now
            path.append((x, y))
        elif path and now - last_ball > 8:
            print("Ball gone, but no Play again button was recognised. "
                  "Send runs_android/calibration.png.")
            break
    RUNS.mkdir(exist_ok=True)
    cv2.imwrite(str(RUNS / "calibration.png"), phone.frame)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RUNS / f"calibration-{stamp}.json").write_text(json.dumps(path))
    walls = measure_walls(path)
    if not walls:
        return print("Not enough bounces. Run --calibrate again and play a bit longer.")
    SETTINGS.write_text(json.dumps(walls))
    print("Saved", walls)


def sweep(phone, stop):
    region = pong.prepare(None, stop)
    if not region:
        return print("Can't see the paddle. Is the game open?")
    w = region[2]
    x, y, pw, ph = pong.find_paddle(phone.frame)
    at = ((x + pw / 2) * w / pong.WIDTH, (y + ph / 2) * w / pong.WIDTH)
    pong.press(at)
    for dx in (-w * 0.3, w * 0.3, 0):
        end = (w / 2 + dx, at[1])
        pong.glide(at, end, step=12, delay=0.015)
        at = end
        time.sleep(0.3)
    pong.mouse("up", at)
    print("Did the paddle go left, right, then centre?")


class Session:                      # what train.Trainer.play needs from its window
    def __init__(self, stop):
        self.stop, self.region, self.message = stop, True, ""


def main():
    pong.RUNS = train.pong.RUNS = RUNS
    train.STATE, train.HISTORY = RUNS / "learner.json", RUNS / "learner_history.jsonl"
    train.GAMES = RUNS / "games.csv"
    if "--report" in sys.argv:
        return train.report()
    calibrating = "--calibrate" in sys.argv
    if not calibrating and "--test" not in sys.argv:
        if not SETTINGS.exists():
            sys.exit("Run  python3 android.py --calibrate  first.")
    if SETTINGS.exists() and not calibrating:
        pong.GEOMETRY.update(json.loads(SETTINGS.read_text()))
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    phone = Phone()
    try:
        connect_up(phone)
        if calibrating:
            calibrate(phone, stop)
        elif "--test" in sys.argv:
            sweep(phone, stop)
        else:
            session = Session(stop)
            train.Trainer.play(session)
            print(session.message)
    finally:
        phone.close()


if __name__ == "__main__":
    main()