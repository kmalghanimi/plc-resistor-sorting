import argparse
import platform
import subprocess
from threading import Condition, Thread
from collections import deque
from math import gcd
from pathlib import Path
from time import monotonic, sleep, time_ns

import serial

import cv2
import joblib
import numpy as np

from resistors_v2 import CLASSES, color_profile, profile_features


CAMERA_NAME = "Global Shutter Camera"
# Same as Windows Camera: 0.9MP 16:9 (1280x720), 720p 16:9 60fps, flicker reduction 60 Hz.
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
CAMERA_ASPECT = (16, 9)
CAMERA_FPS = 60
POWERLINE_HZ = 60
WINDOW = "Resistor inspection"
BASE_UI_SCALE = 2
WINDOW_SCALE = 0.75
UI_SCALE = BASE_UI_SCALE * WINDOW_SCALE
BAR = round(76 * UI_SCALE)
BUTTON_HEIGHT = round(38 * UI_SCALE)
TEXT_THICKNESS = max(1, round(UI_SCALE))
SERIAL_PORT = "COM17"

CALIBRATION_INTERVAL = 0.12
TILE = 16
COLOR_BINS = 512
TAUGHT_MIN_PIXELS = 40
MIN_CALIBRATION_SAMPLES = 5
# Minimum connected area in native camera pixels.
MIN_PIXELS = 40
# Native pixels at 1280x720; ignore tiny components before merging candidates.
MIN_COMPONENT_SPAN = 14
MIN_RUN_AREA = 180  # Connected-component area in native camera pixels.
ENTRY_CONFIRM_FRAMES = 3
# BGR levels (0..255). Learn only repeatable empty-belt pixels.
CALIBRATION_SPREAD = 18
BACKGROUND_MARGIN = 10
MIN_ENTRY_PIXELS = 12  # Actual foreground pixels inside TARGET.
MAX_DRIFT = 4
SETTLE_SECONDS = 0.4
GATE_SETTLE_SECONDS = 0.8  # ESP32 requires 0.7 s after issuing the gate pulse.
GATE_REPLY_TIMEOUT = 2.0
OUTPUT = Path("camera_captures")
MODEL_PATH = Path(__file__).with_name("resistor_model_v2.joblib")
ACCEPT_SCORES = {"15 ohm": 0.97, "2k ohm": 0.98}
SERVO_COMMANDS = {"15 ohm": b"R", "2k ohm": b"T"}
SERVO_REPLIES = {b"R": "SERVO1: BOX 2", b"T": "SERVO1: BOX 1"}

BUTTONS = [
    ("r", "BELT (R)"),
    ("t", "TARGET (T)"),
    ("b", "CALIBRATE (B)"),
    ("s", "SAMPLE (S)"),
    ("d", "MASK (D)"),
    ("n", "NEXT (N)"),
    ("q", "QUIT (Q)"),
]
KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def send_command(board, command, reason):
    board.write(command)
    print(f"[{monotonic():.3f}] {SERIAL_PORT} sent {command.decode()} ({reason})", flush=True)


def require_sorting_firmware(board):
    board.reset_input_buffer()
    send_command(board, b"?", "check sorting firmware")
    deadline = monotonic() + 2
    pending = bytearray()
    while monotonic() < deadline:
        pending.extend(board.read(board.in_waiting))
        while b"\n" in pending:
            line, _, remainder = pending.partition(b"\n")
            pending = bytearray(remainder)
            if line.strip() == b"SORT: V3":
                return
        sleep(.01)
    raise RuntimeError("Sorting mode requires DualServoSortingV3 on the ESP32.")


def load_v2_model(path):
    if not path.is_file():
        raise RuntimeError(
            f"Missing {path.name}. Place your trained V2 model next to this script."
        )
    model = joblib.load(path)
    if model.get("version") != 2 or tuple(model["classifier"].classes_) != CLASSES:
        raise RuntimeError(f"{path.name} must be the trained resistor V2 model.")
    return model


def classify_frame(native_bgr, model):
    """Use the same full-frame RGB input and decision rule as V2 testing."""
    rgb = cv2.cvtColor(native_bgr, cv2.COLOR_BGR2RGB)
    profile = color_profile(rgb, model["background"])
    if profile is None:
        return "Reject", "body not found"
    classifier = model["classifier"]
    scores = classifier.predict_proba(profile_features(profile)).mean(axis=0)
    winner = int(scores.argmax())
    raw_label = str(classifier.classes_[winner])
    score = float(scores[winner])
    threshold = ACCEPT_SCORES.get(raw_label)
    if threshold is not None and score < threshold:
        return "Reject", f"V2 predicted {raw_label}, score {score:.1%}, below {threshold:.0%}"
    return raw_label, f"V2 score {score:.1%}"


def save_inspection(native_bgr, model):
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"capture_{time_ns()}.png"
    if not cv2.imwrite(str(path), native_bgr):
        raise RuntimeError(f"تعذّر حفظ الصورة: {path}")
    label, detail = classify_frame(native_bgr, model)
    print(f"[{monotonic():.3f}] V2: {label} | {detail} | {path}", flush=True)
    return label, detail


class WindowsCamera:
    """Receive complete BGR frames; the inspection loop picks up the latest one."""
    width, height = CAMERA_WIDTH, CAMERA_HEIGHT

    def __init__(self):
        from imageio_ffmpeg import get_ffmpeg_exe

        command = [
            get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "dshow", "-video_size", f"{self.width}x{self.height}",
            "-framerate", str(CAMERA_FPS), "-vcodec", "mjpeg", "-i", f"video={CAMERA_NAME}",
            "-an", "-fps_mode", "passthrough", "-pix_fmt", "bgr24",
            "-f", "rawvideo", "pipe:1",
        ]
        self.ready = Condition()
        self.capture_fps = 0.0
        self.frame = None
        self.ended = False
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE)
        self.reader = Thread(target=self._receive, daemon=True)
        self.reader.start()

    def _receive(self):
        size = self.width * self.height * 3
        arrivals = deque(maxlen=121)
        try:
            while True:
                data = self.process.stdout.read(size)
                if len(data) != size:
                    break
                frame = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 3)
                with self.ready:
                    arrivals.append(monotonic())
                    if len(arrivals) >= 2 and arrivals[-1] > arrivals[0]:
                        self.capture_fps = (len(arrivals) - 1) / (arrivals[-1] - arrivals[0])
                    self.frame = frame
                    self.ready.notify()
        finally:
            with self.ready:
                self.ended = True
                self.ready.notify_all()

    def read(self, timeout=2):
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None or self.ended, timeout)
            frame, self.frame = self.frame, None
            return frame is not None, frame

    def release(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.reader.join()
        self.process.stdout.close()


def open_linux_camera(index=0):
    cam = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    # V4L2 power_line_frequency: 0 = off, 1 = 50 Hz, 2 = 60 Hz.
    try:
        subprocess.run(["v4l2-ctl", "-d", f"/dev/video{index}", "-c",
                        f"power_line_frequency={2 if POWERLINE_HZ == 60 else 1}"],
                    check=True, capture_output=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        print(f"Warning: could not set flicker reduction to {POWERLINE_HZ} Hz.", flush=True)
    return cam


def open_camera():
    windows = platform.system() == "Windows"
    cam = WindowsCamera() if windows else open_linux_camera()
    try:
        ok, frame = cam.read(timeout=12) if windows else cam.read()
        if not ok or frame is None:
            raise RuntimeError("Camera did not deliver frames. Close Windows Camera and retry.")
        height, width = frame.shape[:2]
        aw, ah = CAMERA_ASPECT
        if (width, height) != (CAMERA_WIDTH, CAMERA_HEIGHT) or width * ah != height * aw:
            raise RuntimeError(f"Camera gave {width}x{height}, expected "
                            f"{CAMERA_WIDTH}x{CAMERA_HEIGHT} ({aw}:{ah}).")
        fps = CAMERA_FPS if windows else cam.get(cv2.CAP_PROP_FPS)
        print(f"{CAMERA_NAME} | {width}x{height} | {aw}:{ah} | MJPEG | "
            f"{fps:.0f} fps | flicker {POWERLINE_HZ} Hz", flush=True)
        return cam, (width, height)
    except BaseException:
        cam.release()
        raise


def preview_size(w, h):
    base_bar = 76 * BASE_UI_SCALE
    available_w, available_h = w * BASE_UI_SCALE, h * BASE_UI_SCALE + base_bar
    if platform.system() == "Windows":
        import ctypes
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        available_w = max(320, user32.GetSystemMetrics(0) - 60)
        available_h = max(240, user32.GetSystemMetrics(1) - 120)
    unit = gcd(w, h)
    rw, rh = w // unit, h // unit
    fitted_w = min(w * BASE_UI_SCALE, available_w)
    fitted_h = min(h * BASE_UI_SCALE + base_bar, available_h)
    fitted_video_units = min(unit * BASE_UI_SCALE, fitted_w // rw, (fitted_h - base_bar) // rh)
    video_units = int(fitted_video_units * WINDOW_SCALE)
    if video_units < 1:
        raise RuntimeError("Screen is too small for an uncropped camera preview.")
    canvas_w = round(fitted_w * WINDOW_SCALE)
    return canvas_w, video_units * rh + BAR, video_units * rw, video_units * rh


def inside(box, region):
    x, y, w, h = box
    rx, ry, rw, rh = region
    return rx <= x and ry <= y and x + w <= rx + rw and y + h <= ry + rh


def tile_colors(frame):
    # Each tile remembers coarse BGR colours observed on the moving, empty belt.
    h, w = frame.shape[:2]
    tiles = (np.arange(h, dtype=np.int32)[:, None] // TILE) * ((w + TILE - 1) // TILE)
    tiles = tiles + np.arange(w, dtype=np.int32) // TILE
    bins = (frame[:, :, 0].astype(np.int32) >> 5) * 64
    bins += (frame[:, :, 1].astype(np.int32) >> 5) * 8
    return tiles * COLOR_BINS + bins + (frame[:, :, 2] >> 5)


class BeltCalibration:
    def __init__(self, height, width):
        tiles = ((height + TILE - 1) // TILE) * ((width + TILE - 1) // TILE)
        self.colour_hits = np.zeros(tiles * COLOR_BINS, np.uint8)
        self.glare_hits = np.zeros((height, width), np.uint8)
        self.hist = np.zeros((3, 256), np.int64)
        self.total = self.count = 0
        self.low = self.high = None

    def observe(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        glare = cv2.inRange(hsv, (0, 0, 175), (179, 80, 255))
        cv2.add(self.glare_hits, (glare != 0).astype(np.uint8), dst=self.glare_hits)
        keys = np.unique(tile_colors(frame))
        self.colour_hits[keys] = np.minimum(self.colour_hits[keys], 254) + 1
        pixels = hsv[::4, ::4].reshape(-1, 3)
        h, sat, v = pixels.T
        green = pixels[(h >= 25) & (h <= 105) & (sat >= 25) & (v >= 20)]
        for channel in range(3):
            self.hist[channel] += np.bincount(green[:, channel], minlength=256)
        self.total += len(pixels)
        if self.count == 0:
            self.low = frame.copy()
            self.high = frame.copy()
        else:
            np.minimum(self.low, frame, out=self.low)
            np.maximum(self.high, frame, out=self.high)
        self.count += 1

    def finish(self):
        cumulative = self.hist.cumsum(axis=1)
        n = int(cumulative[0, -1])
        if self.count < MIN_CALIBRATION_SAMPLES or n < 0.70 * self.total:
            return None, None
        lows = [int(row.searchsorted(0.02 * n)) for row in cumulative]
        high_h = int(cumulative[0].searchsorted(0.98 * n))
        bounds = ((max(25, lows[0]-8), max(15, lows[1]-25), max(12, lows[2]-30)),
                (min(105, high_h+8), 255, 255))
        glare_zone = cv2.dilate((self.glare_hits >= 2).astype(np.uint8), KERNEL)
        return bounds, (*background_limits(self.low, self.high), glare_zone, self.colour_hits >= 2)


def matching_component(stats, candidates, previous):
    # Follow the bypassed component by overlap between successive frames.
    px, py, pw, ph = previous
    best_label, best_score = None, 0.0
    for label in candidates:
        x, y, w, h = map(int, stats[label][:4])
        dx = max(0, min(x + w, px + pw) - max(x, px))
        dy = max(0, min(y + h, py + ph) - max(y, py))
        overlap = dx * dy
        score = overlap / (w * h + pw * ph - overlap)
        if score > best_score:
            best_label, best_score = label, score
    return best_label


def background_limits(low, high):
    # Ignore stable pixels only while they still look like the empty reference.
    stable = cv2.inRange(high - low, (0, 0, 0), (CALIBRATION_SPREAD,) * 3)
    low = cv2.subtract(low, (BACKGROUND_MARGIN,) * 4)
    high = cv2.add(high, (BACKGROUND_MARGIN,) * 4)
    return low, high, stable


def appearance(hsv, labels, label, box):
    x, y, w, h = box
    region = hsv[y:y+h, x:x+w]
    selected = (labels[y:y+h, x:x+w] == label).astype(np.uint8)
    hist = cv2.calcHist([region], [0, 1, 2], selected, [8, 3, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, None, alpha=1, norm_type=cv2.NORM_L1).reshape(-1)


def component_aspect(labels, label, box):
    x, y, w, h = box
    points = cv2.findNonZero((labels[y:y+h, x:x+w] == label).astype(np.uint8))
    a, b = cv2.minAreaRect(points)[1]
    return (max(a, b) + 1) / (min(a, b) + 1)


def detect(belt_frame, bounds, background, bypass_boxes, reference, teach_box, entry_box=None):
    hsv = cv2.cvtColor(belt_frame, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_not(cv2.inRange(hsv, *bounds))
    low, high, stable, glare_zone, learned_colors = background
    unchanged = cv2.bitwise_and(stable, cv2.inRange(belt_frame, low, high))
    mask[unchanged != 0] = 0
    glare_now = cv2.inRange(hsv, (0, 0, 175), (179, 80, 255))
    mask[(glare_now != 0) & (glare_zone != 0)] = 0
    # Keep full object outlines but require some body before closing joins pixels.
    core = cv2.erode(mask, KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    foreground = mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)

    if cv2.countNonZero(mask) > 0.30 * mask.size:
        return None, "HOLD - CHECK MASK", mask, None, bypass_boxes

    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    has_body = np.zeros(len(areas), dtype=bool)
    has_body[labels[core != 0]] = True
    evidence = np.bincount(labels[foreground != 0], minlength=len(areas))
    teaching_or_taught = teach_box is not None or reference is not None
    minimum = TAUGHT_MIN_PIXELS if teaching_or_taught else MIN_PIXELS
    keep = (evidence >= minimum) & (np.max(stats[:, 2:4], axis=1) >= MIN_COMPONENT_SPAN)
    if teach_box is None:
        keep &= areas >= MIN_RUN_AREA
    if not teaching_or_taught:
        keep &= has_body
        if keep[1:].any():
            familiar = learned_colors[tile_colors(belt_frame)]
            novel_counts = np.bincount(labels[(foreground != 0) & ~familiar], minlength=len(areas))
            keep &= novel_counts >= np.maximum(4, evidence * 0.15)
    keep[0] = False  # Label zero is the background.
    for label in np.flatnonzero(keep):
        box = tuple(map(int, stats[label, :4]))
        if teach_box is not None:
            keep[label] = inside(box, teach_box)
        elif reference is not None:
            ref_area, ref_hist, ref_aspect = reference
            if not 0.50 <= areas[label] / ref_area <= 2.0:
                keep[label] = False
            else:
                hist = appearance(hsv, labels, label, box)
                aspect = component_aspect(labels, label, box)
                keep[label] = 0.5 <= aspect / ref_aspect <= 2 and cv2.compareHist(ref_hist, hist, cv2.HISTCMP_BHATTACHARYYA) <= 0.55
    accepted = np.flatnonzero(keep)
    visible_bypassed = []
    for previous in bypass_boxes:
        label = matching_component(stats, accepted, previous)
        if label is not None:
            visible_bypassed.append(tuple(map(int, stats[label, :4])))
            keep[label] = False
            accepted = accepted[accepted != label]
    bypass_boxes = visible_bypassed

    if entry_box is not None and accepted.size:
        x, y, w, h = entry_box
        region = np.s_[y:y+h, x:x+w]
        counts = np.bincount(labels[region][foreground[region] != 0], minlength=len(areas))
        entry_min = min(MIN_ENTRY_PIXELS, max(4, int(reference[0] * 0.20))) if reference else MIN_ENTRY_PIXELS
        eligible = accepted[counts[accepted] >= entry_min]
        if eligible.size:
            accepted = eligible
        else:
            return None, "WATCHING TARGET", (keep.astype(np.uint8) * 255)[labels], 0, bypass_boxes

    if not accepted.size:
        return None, "WAITING", np.zeros_like(mask), 0, bypass_boxes

    mask = (keep.astype(np.uint8) * 255)[labels]
    parts = stats[accepted[np.argsort(areas[accepted])[::-1]]]
    largest = int(parts[0][cv2.CC_STAT_AREA])

    x, y, w, h = map(int, parts[0][:4])
    if teach_box is not None and len(accepted) == 1:
        label = accepted[0]
        box = (x, y, w, h)
        reference_data = largest, appearance(hsv, labels, label, box), component_aspect(labels, label, box)
        return (x, y, w, h), "LEARNED", mask, reference_data, bypass_boxes
    if teach_box is not None:
        return None, "HOLD - NEED ONE SAMPLE", mask, None, bypass_boxes
    second = int(parts[1][cv2.CC_STAT_AREA]) if len(parts) > 1 else 0
    status = "HOLD - TWO BLOBS" if largest < 2 * second else "TRACKING"
    return (x, y, w, h), status, mask, largest, bypass_boxes


def view_box(box):
    x, y, w, h = box
    return (
        VIDEO_LEFT + x * VIEW_W // WIDTH,
        BAR + y * VIEW_H // HEIGHT,
        VIDEO_LEFT + (x + w) * VIEW_W // WIDTH,
        BAR + (y + h) * VIEW_H // HEIGHT,
    )


def put(image, text, point):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = TEXT_THICKNESS
    width, _ = cv2.getTextSize(text, font, 1, thickness)[0]
    scale = min(.55 * UI_SCALE, (image.shape[1] - point[0] - 10) / max(width, 1))
    cv2.putText(image, text, point, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


ui = dict(action=None, mode=None, start=None, cursor=None, selection=None)


def mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < CANVAS_W:
        if 0 <= y < BUTTON_HEIGHT:
            ui["action"] = BUTTONS[x * len(BUTTONS) // CANVAS_W][0]
        elif ui["mode"] is not None and VIDEO_LEFT <= x < VIDEO_LEFT + VIEW_W and BAR <= y < BAR + VIEW_H:
            ui["start"] = ui["cursor"] = (x, y)

    if ui["start"] is None or event not in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
        return

    end = (max(VIDEO_LEFT, min(x, VIDEO_LEFT + VIEW_W - 1)), max(BAR, min(y, BAR + VIEW_H - 1)))
    ui["cursor"] = end
    if event == cv2.EVENT_LBUTTONUP:
        x0, y0 = ui["start"]
        left, right = sorted((x0 - VIDEO_LEFT, end[0] - VIDEO_LEFT))
        top, bottom = sorted((y0 - BAR, end[1] - BAR))
        if right - left >= 5 and bottom - top >= 5:
            x1, x2 = left * WIDTH // VIEW_W, (right + 1) * WIDTH // VIEW_W
            y1, y2 = top * HEIGHT // VIEW_H, (bottom + 1) * HEIGHT // VIEW_H
            ui["selection"] = (ui["mode"], (x1, y1, x2 - x1, y2 - y1))
        ui["start"] = ui["cursor"] = None


camera = None
board = None
serial_buffer = bytearray()
running = False
armed = False
bypass_boxes = []
belt = target = bounds = None
calibration_started = None
last_sample = 0.0
calibration = background = None
anchor = stable_since = last_result = None
entry_candidate = None
entry_frames = 0
resume_at = resume_box = expected_gate_reply = gate_reply_deadline = None
reference = None
show_mask = False
times = deque(maxlen=61)
note = "Select BELT, then TARGET, then CALIBRATE."

parser = argparse.ArgumentParser()
parser.add_argument("--sort", action="store_true", help="Enable servo motion with matching ESP32 firmware")
args = parser.parse_args()

try:
    model = load_v2_model(MODEL_PATH)
    board = serial.Serial(SERIAL_PORT, 9600, write_timeout=1)
    sleep(2)
    send_command(board, b"0", "startup")
    if args.sort:
        require_sorting_firmware(board)
    camera, (WIDTH, HEIGHT) = open_camera()
    CANVAS_W, CANVAS_H, VIEW_W, VIEW_H = preview_size(WIDTH, HEIGHT)
    VIDEO_LEFT = (CANVAS_W - VIEW_W) // 2
    view = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    picture = view[BAR:BAR + VIEW_H, VIDEO_LEFT:VIDEO_LEFT + VIEW_W]
    print(f"Source {WIDTH}x{HEIGHT} | video {VIEW_W}x{VIEW_H} | "
        f"window content {CANVAS_W}x{CANVAS_H}", flush=True)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(WINDOW, mouse)
    poll_key = getattr(cv2, "pollKey", None)

    while True:
        ok, native = camera.read()
        if not ok or native is None or native.shape[:2] != (HEIGHT, WIDTH):
            raise RuntimeError("انقطعت قراءة الكاميرا.")
        now = monotonic()
        frame = native

        action, ui["action"] = ui["action"], None
        # Read only available bytes so a partial serial line never stalls the camera.
        serial_buffer.extend(board.read(board.in_waiting))
        while b"\n" in serial_buffer:
            line, _, tail = serial_buffer.partition(b"\n")
            serial_buffer = bytearray(tail)
            event = line.decode("ascii", errors="replace").strip()
            print(f"[ESP32] {event}", flush=True)
            if expected_gate_reply is not None and event == expected_gate_reply:
                expected_gate_reply = gate_reply_deadline = None
                resume_at = monotonic() + GATE_SETTLE_SECONDS
            if event in ("SERVO1: BLOCKED", "SERVO2: BLOCKED"):
                resume_at = resume_box = expected_gate_reply = gate_reply_deadline = None
                last_result = f"{event} | Belt stopped"
                if action == "n":
                    action = None
            if event in ("BELT: BLOCKED", "BELT: INTERRUPTED") or event.startswith("ERROR: PWM"):
                running = armed = False
                resume_at = resume_box = expected_gate_reply = gate_reply_deadline = None
                bypass_boxes.clear()
                anchor = stable_since = last_result = None
                note = "Belt stopped. Check servo return before pressing NEXT."
                if calibration is not None:
                    calibration = calibration_started = bounds = background = None
                    note = "Calibration interrupted. Press B to retry."
                if action in ("n", "b"):
                    action = None
        if action == "q":
            break
        if action in ("r", "t", "b"):
            resume_at = resume_box = expected_gate_reply = gate_reply_deadline = None
        if gate_reply_deadline is not None and now >= gate_reply_deadline:
            resume_box = expected_gate_reply = gate_reply_deadline = None
            last_result = "Gate reply timeout | Belt stopped"
            if action == "n":
                action = None
        if action == "n" and resume_box is not None:
            action = None
        auto_start = action is None and resume_at is not None and now >= resume_at
        if auto_start:
            action = "n"
        if action in ("r", "t"):
            calibration = calibration_started = None
            reference = None
            send_command(board, b"0", f"setup button {action.upper()}")
            running = armed = False
            bypass_boxes = []
        if action in ("r", "t"):
            if action == "t" and belt is None:
                note = "Select BELT first."
            else:
                ui.update(mode=action, start=None, cursor=None, selection=None)
                calibration_started = anchor = stable_since = None
                note = "Drag a rectangle on the video."
        elif action == "d":
            show_mask = not show_mask

        if ui["selection"] is not None:
            mode, box = ui["selection"]
            ui["selection"] = None
            if mode == "r":
                belt = box
                target = bounds = last_result = None
                ui["mode"] = None
                note = "BELT saved. Select TARGET."
            elif inside(box, belt):
                target = box
                ui["mode"] = None
                note = "Empty the belt and press CALIBRATE."
            else:
                note = "Draw TARGET fully inside BELT."

        if action == "b":
            if target is None or ui["mode"] is not None:
                note = "Finish selecting BELT and TARGET first."
            elif calibration is not None:
                send_command(board, b"0", "finish moving-belt calibration")
                running = armed = False
                bounds, background = calibration.finish()
                calibration = calibration_started = None
                note = ("Belt learned. Press NEXT, or teach a sample with S." if bounds
                        else "Calibration failed. Keep the belt empty and green, then retry B.")
            else:
                reference = bounds = background = last_result = anchor = stable_since = None
                bypass_boxes.clear()
                armed = False
                calibration = BeltCalibration(belt[3], belt[2])
                send_command(board, b"1", "start empty-belt calibration")
                running = True
                calibration_started = now
                last_sample = now
                note = "Keep belt empty. Press B again after one full belt turn."

        view[:BAR].fill(0)
        if (VIEW_W, VIEW_H) == (WIDTH, HEIGHT):
            picture[:] = frame
        else:
            interpolation = cv2.INTER_AREA if VIEW_W < WIDTH else cv2.INTER_LINEAR
            cv2.resize(native, (VIEW_W, VIEW_H), dst=picture, interpolation=interpolation)
        status, tracked, largest = "SETUP", None, None
        mask = None

        if belt is not None and target is not None and ui["mode"] is None:
            bx, by, bw, bh = belt
            belt_frame = frame[by:by + bh, bx:bx + bw]

            if calibration is not None:
                if now - last_sample >= CALIBRATION_INTERVAL:
                    calibration.observe(belt_frame)
                    last_sample = now
                status = f"CALIBRATING {now - calibration_started:.1f}s | Samples: {calibration.count}"

            if bounds is not None:
                teaching = action == "s" and not running and not armed
                tx, ty, tw, th = target
                target_local = (tx - bx, ty - by, tw, th)
                requesting_start = action == "n" and not running
                entry_box = target_local if armed and not requesting_start else None
                local_box, status, mask, largest, bypass_boxes = detect(
                    belt_frame, bounds, background, [] if teaching else bypass_boxes,
                    reference, target_local if teaching else None, entry_box
                )
                if teaching:
                    if status == "LEARNED":
                        reference = largest
                        largest = reference[0]
                        note = "Sample learned. Remove it, then press NEXT."
                    else:
                        note = "Place one sample fully inside TARGET and press SAMPLE."

                if local_box is not None:
                    x, y, w, h = local_box
                    tracked = (bx + x, by + y, w, h)

        if action == "n" and not running:
            if not auto_start:
                last_result = None
            if status in ("WAITING", "TRACKING"):
                if auto_start:
                    bypass_boxes.append(resume_box)
                    reason = "AUTO: inspection complete"
                    status = "BYPASS"
                elif status == "TRACKING":
                    bypass_boxes.append(local_box)
                    reason = "NEXT: bypass current sample"
                    status = "BYPASS"
                else:
                    reason = "NEXT: belt clear"
                send_command(board, b"1", reason)
                running = armed = True
                anchor = stable_since = None
                note = "Belt run requested. Watching for a sample entering TARGET."
            else:
                note = f"NEXT blocked ({status}). Check BELT and calibration, then press NEXT."
                if auto_start:
                    last_result = f"Auto restart held ({status}) | Check TARGET"
                print(f"[{now:.3f}] {note} Blob area: {largest}", flush=True)
            if auto_start:
                resume_at = resume_box = None

        if running and armed and status == "TRACKING":
            # Match the same component in successive processed frames.
            overlaps = entry_candidate is not None and matching_component(
                (tracked,), (0,), entry_candidate
            ) is not None
            entry_frames = entry_frames + 1 if overlaps else 1
            entry_candidate = tracked
            if entry_frames >= ENTRY_CONFIRM_FRAMES:
                send_command(board, b"0", f"sample entered TARGET: {largest} px at {tracked}")
                running = False
                last_result = None
                entry_candidate, entry_frames = None, 0
            else:
                status = f"CONFIRMING TARGET {entry_frames}/{ENTRY_CONFIRM_FRAMES}"
        else:
            entry_candidate, entry_frames = None, 0

        if armed and not running and status == "TRACKING":
            note = "Sample detected. Waiting for a stable image."
            if anchor is None or max(abs(a - b) for a, b in zip(anchor, tracked)) > MAX_DRIFT:
                anchor, stable_since = tracked, now
            if now - stable_since >= SETTLE_SECONDS:
                label, detail = save_inspection(native, model)
                command = SERVO_COMMANDS.get(label)
                last_result = f"{label} | {detail}"
                if args.sort:
                    resume_box = local_box
                    if command is None:
                        # The stop command already returned the gate to its base.
                        resume_at = monotonic() + GATE_SETTLE_SECONDS
                    else:
                        send_command(board, command, f"classified {label}")
                        expected_gate_reply = SERVO_REPLIES[command]
                        gate_reply_deadline = monotonic() + GATE_REPLY_TIMEOUT
                armed = False
                status = "STOP - CLASSIFIED"
            else:
                status = "STOP - SETTLING"
        else:
            anchor = stable_since = None

        if armed and not running and status in ("WAITING", "WATCHING TARGET"):
            # The sample left the view before a stable capture was possible.
            armed = False
            note = "Sample left TARGET before capture. Press NEXT to start."

        if bypass_boxes and running and status in ("WAITING", "BYPASS"):
            status = "BYPASS - CURRENT SAMPLE"

        if show_mask and mask is not None:
            l, t, r, b = view_box(belt)
            small_mask = cv2.resize(mask, (r - l, b - t), interpolation=cv2.INTER_NEAREST)
            view[t:b, l:r] = cv2.cvtColor(small_mask, cv2.COLOR_GRAY2BGR)

        tracked_color = (0, 165, 255) if status.startswith("HOLD") else (0, 220, 0)
        for box, color in ((belt, (255, 180, 0)), (target, (0, 220, 255)),
                        (tracked, tracked_color)):
            if box is not None:
                l, t, r, b = view_box(box)
                cv2.rectangle(view, (l, t), (r - 1, b - 1), color, 2)

        if target is not None:
            l, t, r, b = view_box(target)
            cv2.drawMarker(view, ((l+r)//2, (t+b)//2), (0, 220, 255),
                        cv2.MARKER_CROSS, 16, 2)

        if ui["start"] is not None:
            cv2.rectangle(view, ui["start"], ui["cursor"], (255, 255, 255), 2)

        times.append(monotonic())
        span = times[-1] - times[0]
        fps = (len(times) - 1) / span if span > 0 else 0.0

        for i, (shortcut, label) in enumerate(BUTTONS):
            l = i * CANVAS_W // len(BUTTONS)
            r = (i + 1) * CANVAS_W // len(BUTTONS)
            color = (95, 85, 45) if ui["mode"] == shortcut else (55, 55, 55)
            cv2.rectangle(view, (l + round(4 * WINDOW_SCALE), round(6 * WINDOW_SCALE)),
                          (r - round(5 * WINDOW_SCALE), round(68 * WINDOW_SCALE)), color, -1)
            if shortcut == "b" and calibration is not None:
                label = "STOP (B)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            unit_width = cv2.getTextSize(label, font, 1, TEXT_THICKNESS)[0][0]
            font_scale = min(.55 * UI_SCALE, (r - l - round(12 * WINDOW_SCALE)) / max(1, unit_width))
            text_w = cv2.getTextSize(label, font, font_scale, TEXT_THICKNESS)[0][0]
            cv2.putText(view, label, (l + (r-l-text_w)//2, round(50 * WINDOW_SCALE)), font, font_scale,
                        (255, 255, 255), TEXT_THICKNESS, cv2.LINE_AA)

        area_text = f" | Blob: {largest} px" if largest is not None else ""
        capture_rate = getattr(camera, "capture_fps", None)
        rate_text = f"Camera {capture_rate:.1f} | " if capture_rate is not None else ""
        mode_text = "SORTING" if args.sort else "INSPECTION"
        put(view, f"{mode_text} | {status}{area_text} | {WIDTH}x{HEIGHT} | {rate_text}Live {fps:.1f} FPS", (round(16 * WINDOW_SCALE), round(103 * WINDOW_SCALE)))
        if expected_gate_reply is not None:
            message = f"{last_result} | Waiting for gate reply"
        elif resume_at is not None:
            message = f"{last_result} | Automatic restart"
        elif last_result:
            message = last_result if args.sort else f"{last_result} | Press NEXT to continue"
        else:
            message = note
        put(view, message, (round(16 * WINDOW_SCALE), round(140 * WINDOW_SCALE)))
        cv2.imshow(WINDOW, view)

        key = (poll_key() if poll_key else cv2.waitKey(1)) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key != 255 and chr(key).lower() in "rtbsdnq":
            ui["action"] = chr(key).lower()
finally:
    try:
        if board is not None:
            try:
                send_command(board, b"0", "exit")
            finally:
                board.close()
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
