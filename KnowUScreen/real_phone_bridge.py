#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import random
import re
import logging
import shutil
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Literal

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from PIL import Image, ImageChops, ImageStat

from tell_prompt_protocol import OUTPUT_LANGUAGE, PROMPT_VERSION, action_question, answer_instruction, build_queries, screen_question


ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

PROCESS_TIME_ORIGIN_MS = time.time() * 1000.0 - time.perf_counter() * 1000.0

ADB = os.environ.get("ADB", "adb")
SCRCPY = os.environ.get("SCRCPY", "scrcpy")
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ADB_SERIAL = os.environ.get("ADB_SERIAL", "").strip()
TELL_GENERATE_URL = os.environ.get("TELL_GENERATE_URL", "http://127.0.0.1:8012/generate")

FRAME_FPS = float(os.environ.get("PHONE_BRIDGE_FRAME_FPS", "60"))
CAPTURE_BACKEND = "scrcpy_raw"
SCRCPY_SERVER_JAR = os.environ.get("SCRCPY_SERVER_JAR", "")
SCRCPY_SERVER_VERSION = os.environ.get("SCRCPY_SERVER_VERSION", "")
SCRCPY_DEVICE_SERVER_PATH = os.environ.get("SCRCPY_DEVICE_SERVER_PATH", "/data/local/tmp/scrcpy-server.jar")
SCRCPY_MAX_SIZE = os.environ.get("PHONE_BRIDGE_MAX_SIZE", "0")
SCRCPY_MAX_FPS = os.environ.get("PHONE_BRIDGE_SCRCPY_MAX_FPS", "60")
SCRCPY_BIT_RATE = os.environ.get("PHONE_BRIDGE_BIT_RATE", "4M")
SCRCPY_VIDEO_CODEC_OPTIONS = os.environ.get(
    "PHONE_BRIDGE_VIDEO_CODEC_OPTIONS",
    "repeat-previous-frame-after:long=16666,i-frame-interval:float=1",
).strip()
FRAME_BUFFER_SIZE = int(os.environ.get("PHONE_BRIDGE_FRAME_BUFFER", "180"))
MODEL_HISTORY_SIZE = int(os.environ.get("PHONE_BRIDGE_MODEL_HISTORY", "20"))
JPEG_QUALITY = int(os.environ.get("PHONE_BRIDGE_JPEG_QUALITY", "65"))
MAX_NEW_TOKENS = int(os.environ.get("PHONE_BRIDGE_MAX_NEW_TOKENS", "512"))
POST_ACTION_DELAY_SEC = float(os.environ.get("PHONE_BRIDGE_POST_DELAY", "0.6"))
DIFF_THRESHOLD = float(os.environ.get("PHONE_BRIDGE_DIFF_THRESHOLD", "0.05"))
# H.264/JPEG re-encoding can create tiny differences without any Android UI
# change. Never let that codec noise alone trigger a VLM request.
DIFF_NOISE_FLOOR = float(os.environ.get("PHONE_BRIDGE_DIFF_NOISE_FLOOR", "0.05"))
DIFF_LOCAL_WEIGHT = max(0.0, min(1.0, float(os.environ.get("PHONE_BRIDGE_DIFF_LOCAL_WEIGHT", "0.75"))))
DIFF_LOCAL_WIDTH_RATIO = 1.0 / 3.0
DIFF_LOCAL_HEIGHT_RATIO = 1.0 / 4.0
VIDEO_DEVICE_TS_WAIT_SEC = float(os.environ.get("PHONE_BRIDGE_VIDEO_DEVICE_TS_WAIT_SEC", "1.0"))
TOUCH_LISTENER_ENABLED = os.environ.get("PHONE_BRIDGE_TOUCH_LISTENER", "1") != "0"
TOUCH_AUTO_ANALYZE = os.environ.get("PHONE_BRIDGE_TOUCH_AUTO_ANALYZE", "1") != "0"
TOUCH_MOVE_THRESHOLD_PX = int(os.environ.get("PHONE_BRIDGE_TOUCH_MOVE_THRESHOLD_PX", "80"))
SYSTEM_GESTURE_EDGE_X = float(os.environ.get("PHONE_BRIDGE_SYSTEM_GESTURE_EDGE_X", "0.035"))
SYSTEM_GESTURE_BOTTOM_Y = float(os.environ.get("PHONE_BRIDGE_SYSTEM_GESTURE_BOTTOM_Y", "0.985"))
SYSTEM_GESTURE_UP_MIN_DY = float(os.environ.get("PHONE_BRIDGE_SYSTEM_GESTURE_UP_MIN_DY", "0.035"))
SYSTEM_GESTURE_INWARD_MIN_DX = float(os.environ.get("PHONE_BRIDGE_SYSTEM_GESTURE_INWARD_MIN_DX", "0.04"))
SYSTEM_GESTURE_HOLD_MS = int(os.environ.get("PHONE_BRIDGE_SYSTEM_GESTURE_HOLD_MS", "100"))
IME_POLL_SEC = float(os.environ.get("PHONE_BRIDGE_IME_POLL_SEC", "0.1"))
IME_CLOSE_FRAME_WAIT_SEC = float(os.environ.get("PHONE_BRIDGE_IME_CLOSE_FRAME_WAIT_SEC", "0.5"))
PACKAGE_APP_MAP_PATH = os.environ.get("PHONE_BRIDGE_PACKAGE_APP_MAP", "").strip()

SCREEN_DESCRIPTION_QUERY = screen_question()

GUI_OUTPUT_FIELDS = (
    "current_page",
    "action_relevant_screen_info",
    "action_ui_target",
    "action_purpose",
)


def now_ms() -> float:
    return PROCESS_TIME_ORIGIN_MS + time.perf_counter() * 1000.0


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize_bbox(value: Any) -> list[int] | None:
    """Normalize an action bbox to [x1, y1, x2, y2] in 0-1000 coordinates."""
    if isinstance(value, dict):
        if all(key in value for key in ("x1", "y1", "x2", "y2")):
            value = [value["x1"], value["y1"], value["x2"], value["y2"]]
        elif all(key in value for key in ("left", "top", "right", "bottom")):
            value = [value["left"], value["top"], value["right"], value["bottom"]]
        elif all(key in value for key in ("x", "y", "width", "height")):
            value = [value["x"], value["y"], value["x"] + value["width"], value["y"] + value["height"]]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if max(abs(item) for item in numbers) <= 1.0:
        numbers = [item * 1000.0 for item in numbers]
    x1, y1, x2, y2 = numbers
    x1, x2 = sorted((max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))))
    y1, y2 = sorted((max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def infer_app_name(package: str) -> str:
    package = package.strip()
    if not package:
        return ""
    parts = [part for part in re.split(r"[._]+", package) if part]
    if not parts:
        return package
    common_prefixes = {"com", "android", "org", "net", "cn"}
    while len(parts) > 1 and parts[0].lower() in common_prefixes:
        parts.pop(0)
    return " / ".join(parts[-2:]) if len(parts) >= 2 else parts[0]


def load_package_app_map(path: str = PACKAGE_APP_MAP_PATH) -> dict[str, str]:
    if not path:
        return {}
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in payload.items()
    ):
        raise ValueError("PHONE_BRIDGE_PACKAGE_APP_MAP must contain a package-to-name JSON object")
    return payload


def scrcpy_server_config() -> tuple[Path, str]:
    executable = shutil.which(SCRCPY)
    if SCRCPY_SERVER_JAR:
        path = Path(SCRCPY_SERVER_JAR).expanduser()
    elif executable:
        path = Path(executable).resolve().parent.parent / "share" / "scrcpy" / "scrcpy-server"
    else:
        raise RuntimeError("Install scrcpy or set SCRCPY_SERVER_JAR and SCRCPY_SERVER_VERSION")
    if not path.is_file():
        raise RuntimeError(f"scrcpy-server not found: {path}; set SCRCPY_SERVER_JAR")
    version = SCRCPY_SERVER_VERSION
    if not version:
        result = subprocess.run([SCRCPY, "--version"], capture_output=True, text=True, check=True, timeout=5)
        match = re.search(r"scrcpy\s+([0-9][^\s]*)", result.stdout)
        if not match:
            raise RuntimeError("Cannot detect scrcpy version; set SCRCPY_SERVER_VERSION")
        version = match.group(1)
    return path, version


def thumbnail_data_url(data_url: str, max_width: int = 88, max_height: int = 196) -> str:
    try:
        _, encoded = data_url.split(",", 1)
        raw = base64.b64decode(encoded)
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        rgb.thumbnail((max_width, max_height), resampling)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=72, optimize=False)
        return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")
    except Exception:
        return ""


def bit_rate_to_int(value: str) -> str:
    raw = value.strip().upper()
    if raw.endswith("M"):
        return str(int(float(raw[:-1]) * 1_000_000))
    if raw.endswith("K"):
        return str(int(float(raw[:-1]) * 1_000))
    return raw


def adb_cmd(*args: str, timeout: float = 8) -> subprocess.CompletedProcess[str]:
    cmd = [ADB]
    if ADB_SERIAL:
        cmd.extend(["-s", ADB_SERIAL])
    cmd.extend(args)
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def adb_shell(*args: str, timeout: float = 8) -> str:
    proc = adb_cmd("shell", *args, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "adb shell failed").strip())
    return proc.stdout.strip()


def parse_device_size() -> tuple[int, int]:
    out = adb_shell("wm", "size")
    match = re.search(r"Physical size:\s*(\d+)x(\d+)", out)
    if not match:
        raise RuntimeError(f"Could not parse device size from: {out}")
    return int(match.group(1)), int(match.group(2))


def parse_component(raw: str) -> tuple[str, str, str]:
    component = raw.strip().rstrip("}")
    if "/" not in component:
        return component, "", component
    package, activity = component.split("/", 1)
    if activity.startswith("."):
        activity = package + activity
    return package, activity, component


def read_foreground_app() -> dict[str, Any]:
    out = adb_shell("dumpsys", "window", timeout=8)
    component = ""
    source = ""
    focus_match = re.search(r"mCurrentFocus=Window\{[^}]*\s+u\d+\s+([^}\s]+)\}", out)
    if focus_match and focus_match.group(1) != "null":
        component = focus_match.group(1)
        source = "mCurrentFocus"
    if not component:
        app_match = re.search(r"mFocusedApp=ActivityRecord\{[^}]*\s+u\d+\s+([^}\s]+)", out)
        if app_match and app_match.group(1) != "null":
            component = app_match.group(1)
            source = "mFocusedApp"
    package, activity, normalized = parse_component(component) if component else ("", "", "")
    return {
        "package": package,
        "activity": activity,
        "component": normalized,
        "source": source,
        "updatedAtMs": now_ms(),
        "error": "" if component else "foreground activity not found",
    }


def read_ime_state() -> dict[str, Any]:
    out = adb_shell("dumpsys", "window", timeout=4)
    true_signals = []
    false_signals = []
    if re.search(r"\bmIsImeShowing=true\b", out):
        true_signals.append("mIsImeShowing=true")
    if re.search(r"\bmImeShowing=true\b", out):
        true_signals.append("mImeShowing=true")
    if re.search(r"InsetsSource type=ITYPE_IME[^\n]*\bvisible=true\b", out):
        true_signals.append("ITYPE_IME visible=true")
    if re.search(r"\bmIsImeShowing=false\b", out):
        false_signals.append("mIsImeShowing=false")
    if re.search(r"\bmImeShowing=false\b", out):
        false_signals.append("mImeShowing=false")
    if re.search(r"InsetsSource type=ITYPE_IME[^\n]*\bvisible=false\b", out):
        false_signals.append("ITYPE_IME visible=false")

    ime_frame: dict[str, int] | None = None
    ime_lines = [line for line in out.splitlines() if "InsetsSource type=ITYPE_IME" in line]
    # vivo reports mImeHeight=0, but exposes the real keyboard rectangle in
    # visibleFrame. Prefer that rectangle for touch-vs-keyboard classification.
    for line in ime_lines:
        match = re.search(r"visibleFrame=\[(\d+),(\d+)\]\[(\d+),(\d+)\]", line)
        if match:
            ime_frame = {
                "left": int(match.group(1)),
                "top": int(match.group(2)),
                "right": int(match.group(3)),
                "bottom": int(match.group(4)),
            }
            break
    if ime_frame is None:
        for line in ime_lines:
            match = re.search(r"frame=\[(\d+),(\d+)\]\[(\d+),(\d+)\]", line)
            if match:
                candidate = {
                    "left": int(match.group(1)),
                    "top": int(match.group(2)),
                    "right": int(match.group(3)),
                    "bottom": int(match.group(4)),
                }
                if candidate["right"] > candidate["left"] and candidate["bottom"] > candidate["top"]:
                    ime_frame = candidate
                    break

    height = 0
    height_match = re.search(r"\bmImeHeight=(\d+)", out)
    if height_match:
        height = int(height_match.group(1))
    else:
        hint_match = re.search(r"mInsetsHint=Insets\{left=\d+,\s*top=\d+,\s*right=\d+,\s*bottom=(\d+)\}", out)
        if hint_match:
            height = int(hint_match.group(1))
    if ime_frame and ime_frame["bottom"] > ime_frame["top"]:
        height = max(height, ime_frame["bottom"] - ime_frame["top"])

    package = ""
    window_match = re.search(r"Window\{[^}]+\s+u\d+\s+([^/\s:}]+)[^}]*\s+InputMethod\}", out)
    if window_match:
        package = window_match.group(1)

    visible = bool(true_signals)
    if not true_signals and false_signals:
        visible = False
    if not visible:
        package = ""
    return {
        "visible": visible,
        "height": height,
        "visibleFrame": ime_frame,
        "package": package,
        "signals": true_signals or false_signals,
        "source": "dumpsys window",
        "updatedAtMs": now_ms(),
        "error": "",
    }


@dataclass
class Frame:
    id: int
    captured_at_ms: float
    data: bytes
    width: int
    height: int
    device_ts_ms: float | None = None

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


class FrameBuffer:
    def __init__(self) -> None:
        self._frames: deque[Frame] = deque(maxlen=FRAME_BUFFER_SIZE)
        self._condition = threading.Condition()
        self._next_id = 1
        self._last_error = ""

    def add(self, data: bytes, device_ts_ms: float | None = None) -> None:
        try:
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
        except Exception:
            return
        self.add_known(data, width, height, device_ts_ms=device_ts_ms)

    def add_known(self, data: bytes, width: int, height: int, device_ts_ms: float | None = None) -> None:
        with self._condition:
            frame = Frame(
                id=self._next_id,
                captured_at_ms=now_ms(),
                data=data,
                width=width,
                height=height,
                device_ts_ms=device_ts_ms,
            )
            self._next_id += 1
            self._frames.append(frame)
            self._condition.notify_all()

    def latest(self) -> Frame | None:
        with self._condition:
            return self._frames[-1] if self._frames else None

    def before(self, timestamp_ms: float, safety_ms: float = 0.0) -> Frame | None:
        cutoff = timestamp_ms - safety_ms
        with self._condition:
            for frame in reversed(self._frames):
                if frame.captured_at_ms <= cutoff:
                    return frame
            return self._frames[0] if self._frames else None

    def before_device(self, timestamp_ms: float, safety_ms: float = 0.0) -> Frame | None:
        cutoff = timestamp_ms - safety_ms
        with self._condition:
            for frame in reversed(self._frames):
                if frame.device_ts_ms is not None and frame.device_ts_ms <= cutoff:
                    return frame
            return None

    def wait_device_after(self, min_device_ts_ms: float, timeout_sec: float = 1.0) -> Frame | None:
        deadline = time.time() + timeout_sec
        with self._condition:
            while True:
                for frame in reversed(self._frames):
                    if frame.device_ts_ms is not None and frame.device_ts_ms >= min_device_ts_ms:
                        return frame
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)

    def wait_after(self, min_timestamp_ms: float, timeout_sec: float = 2.0) -> Frame | None:
        deadline = time.time() + timeout_sec
        with self._condition:
            while True:
                for frame in reversed(self._frames):
                    if frame.captured_at_ms >= min_timestamp_ms:
                        return frame
                remaining = deadline - time.time()
                if remaining <= 0:
                    return self._frames[-1] if self._frames else None
                self._condition.wait(timeout=remaining)

    def wait_next(self, last_id: int, timeout_sec: float = 2.0) -> Frame | None:
        deadline = time.time() + timeout_sec
        with self._condition:
            while True:
                if self._frames and self._frames[-1].id > last_id:
                    return self._frames[-1]
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)

    def frames_after(
        self,
        last_id: int = 0,
        min_captured_at_ms: float | None = None,
        max_captured_at_ms: float | None = None,
        min_device_ts_ms: float | None = None,
        max_device_ts_ms: float | None = None,
    ) -> list[Frame]:
        with self._condition:
            frames = []
            for frame in self._frames:
                if frame.id <= last_id:
                    continue
                if min_captured_at_ms is not None and frame.captured_at_ms < min_captured_at_ms:
                    continue
                if max_captured_at_ms is not None and frame.captured_at_ms > max_captured_at_ms:
                    continue
                if min_device_ts_ms is not None:
                    if frame.device_ts_ms is None or frame.device_ts_ms < min_device_ts_ms:
                        continue
                if max_device_ts_ms is not None:
                    if frame.device_ts_ms is None or frame.device_ts_ms > max_device_ts_ms:
                        continue
                frames.append(frame)
            return frames

    def status(self) -> dict[str, Any]:
        latest = self.latest()
        return {
            "frames": len(self._frames),
            "latest_id": latest.id if latest else None,
            "latest_age_ms": round(now_ms() - latest.captured_at_ms, 1) if latest else None,
            "latest_size": f"{latest.width}x{latest.height}" if latest else None,
            "latest_device_ts_ms": round(latest.device_ts_ms, 3) if latest and latest.device_ts_ms is not None else None,
            "last_error": self._last_error,
        }

    def set_error(self, message: str) -> None:
        with self._condition:
            self._last_error = message
            self._condition.notify_all()


class ScrcpyFrameReader:
    def __init__(self, buffer: FrameBuffer) -> None:
        self.buffer = buffer
        self.thread: threading.Thread | None = None
        self.heartbeat_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.source: subprocess.Popen[bytes] | None = None
        self.ffmpeg: subprocess.Popen[bytes] | None = None
        self.raw_listen_socket: socket.socket | None = None
        self.raw_video_socket: socket.socket | None = None
        self.raw_socket_name: str | None = None
        self.video_pts_lock = threading.Lock()
        self.video_pts_queue: deque[float | None] = deque(maxlen=max(256, FRAME_BUFFER_SIZE * 4))
        self.stats_lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "media_packets_written": 0,
            "ffmpeg_stdin_bytes": 0,
            "raw_stdout_bytes": 0,
            "raw_frames_decoded": 0,
            "last_raw_frame_at_ms": None,
        }

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run_forever, name="scrcpy-frame-reader", daemon=True)
        self.thread.start()
        self.heartbeat_thread = threading.Thread(
            target=self._frame_heartbeat_loop,
            name="scrcpy-frame-heartbeat",
            daemon=True,
        )
        self.heartbeat_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        for sock in (self.raw_video_socket, self.raw_listen_socket):
            if sock:
                try:
                    sock.close()
                except OSError:
                    pass
        for proc in (self.ffmpeg, self.source):
            if proc and proc.poll() is None:
                proc.terminate()

    def _log_stream(self, name: str, stream: Any) -> None:
        while not self.stop_event.is_set():
            line = stream.readline()
            if not line:
                break
            logger.info("%s: %s", name, line.decode("utf-8", "replace").rstrip())

    def _run_forever(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._run_scrcpy_raw_loop()
            except Exception as exc:
                self.buffer.set_error(str(exc))
            self._cleanup()
            if not self.stop_event.is_set():
                time.sleep(1.0)

    def _frame_heartbeat_loop(self) -> None:
        # scrcpy may omit duplicate frames while the phone is idle. Reuse the
        # last decoded frame with a new bridge-clock timestamp so action/frame
        # alignment stays current without reading the Mac display or taking a
        # second screenshot. A real decoded frame always supersedes it.
        interval = 1.0 / max(30.0, FRAME_FPS)
        while not self.stop_event.is_set():
            latest = self.buffer.latest()
            stream_live = bool(
                self.source
                and self.source.poll() is None
                and self.ffmpeg
                and self.ffmpeg.poll() is None
            )
            if stream_live and latest and now_ms() - latest.captured_at_ms >= interval * 1000.0:
                self.buffer.add_known(latest.data, latest.width, latest.height)
            time.sleep(interval)


    def _read_exact_socket(self, sock: socket.socket, size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size and not self.stop_event.is_set():
            try:
                chunk = sock.recv(size - len(chunks))
            except socket.timeout:
                continue
            if not chunk:
                raise RuntimeError("scrcpy raw video socket closed")
            chunks.extend(chunk)
        if len(chunks) < size:
            raise RuntimeError("scrcpy raw video read stopped")
        return bytes(chunks)


    def _consume_ffmpeg_raw_frames(self, width: int, height: int) -> None:
        assert self.ffmpeg is not None
        assert self.ffmpeg.stdout is not None
        frame_size = width * height * 3
        fd = self.ffmpeg.stdout.fileno()
        raw_buf = bytearray()
        while not self.stop_event.is_set():
            try:
                chunk = os.read(fd, min(65536, frame_size - len(raw_buf)))
            except OSError:
                break
            if not chunk:
                break
            raw_buf.extend(chunk)
            with self.stats_lock:
                self.stats["raw_stdout_bytes"] = int(self.stats.get("raw_stdout_bytes") or 0) + len(chunk)
            if len(raw_buf) < frame_size:
                continue
            raw = bytes(raw_buf[:frame_size])
            del raw_buf[:frame_size]
            pts_ms = self._pop_video_pts_ms()
            try:
                img = Image.frombytes("RGB", (width, height), raw)
                out = io.BytesIO()
                img.save(out, format="JPEG", quality=max(50, min(95, JPEG_QUALITY)), optimize=False)
                self.buffer.add_known(out.getvalue(), width, height, device_ts_ms=pts_ms)
                with self.stats_lock:
                    self.stats["raw_frames_decoded"] = int(self.stats.get("raw_frames_decoded") or 0) + 1
                    self.stats["last_raw_frame_at_ms"] = now_ms()
            except Exception as exc:
                self.buffer.set_error(str(exc))

    def _push_video_pts_ms(self, pts_ms: float | None) -> None:
        with self.video_pts_lock:
            self.video_pts_queue.append(pts_ms)

    def _pop_video_pts_ms(self) -> float | None:
        with self.video_pts_lock:
            if not self.video_pts_queue:
                return None
            pts_ms = self.video_pts_queue[-1]
            self.video_pts_queue.clear()
            return pts_ms

    def status(self) -> dict[str, Any]:
        with self.video_pts_lock:
            pts_queue_len = len(self.video_pts_queue)
        with self.stats_lock:
            stats = dict(self.stats)
        stats["pts_queue_len"] = pts_queue_len
        stats["ffmpeg_alive"] = bool(self.ffmpeg and self.ffmpeg.poll() is None)
        stats["source_alive"] = bool(self.source and self.source.poll() is None)
        return stats

    def _scrcpy_pts_to_ms(self, pts_flags: int) -> float | None:
        packet_config_flag = 1 << 63
        packet_key_flag = 1 << 62
        raw_pts = pts_flags & ~(packet_config_flag | packet_key_flag)
        if raw_pts <= 0:
            return None
        # scrcpy video packet PTS is MediaCodec presentation time in microseconds.
        return raw_pts / 1000.0


    def _run_scrcpy_raw_loop(self) -> None:
        server_path, server_version = scrcpy_server_config()

        push = adb_cmd("push", str(server_path), SCRCPY_DEVICE_SERVER_PATH, timeout=10)
        if push.returncode != 0:
            raise RuntimeError((push.stderr or push.stdout or "adb push scrcpy-server failed").strip())

        scid = random.getrandbits(31)
        socket_name = f"scrcpy_{scid:08x}"
        self.raw_socket_name = socket_name
        listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listen_sock.bind(("127.0.0.1", 0))
        listen_sock.listen(1)
        listen_sock.settimeout(8.0)
        self.raw_listen_socket = listen_sock
        local_port = listen_sock.getsockname()[1]

        reverse = adb_cmd("reverse", f"localabstract:{socket_name}", f"tcp:{local_port}", timeout=8)
        if reverse.returncode != 0:
            raise RuntimeError((reverse.stderr or reverse.stdout or "adb reverse failed").strip())

        source_cmd = [ADB]
        if ADB_SERIAL:
            source_cmd.extend(["-s", ADB_SERIAL])
        source_cmd.extend([
            "shell",
            f"CLASSPATH={SCRCPY_DEVICE_SERVER_PATH}",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            server_version,
            f"scid={scid:08x}",
            "log_level=error",
            "audio=false",
            "control=false",
            f"video_bit_rate={bit_rate_to_int(SCRCPY_BIT_RATE)}",
            f"max_size={SCRCPY_MAX_SIZE}",
            f"max_fps={SCRCPY_MAX_FPS}",
            "cleanup=false",
            "power_on=false",
        ])
        if SCRCPY_VIDEO_CODEC_OPTIONS:
            source_cmd.append(f"video_codec_options={SCRCPY_VIDEO_CODEC_OPTIONS}")
        self.source = subprocess.Popen(
            source_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )
        assert self.source.stdout is not None
        assert self.source.stderr is not None
        threading.Thread(target=self._log_stream, args=("scrcpy_raw_server_stdout", self.source.stdout), daemon=True).start()
        threading.Thread(target=self._log_stream, args=("scrcpy_raw_server", self.source.stderr), daemon=True).start()

        try:
            video_sock, _ = listen_sock.accept()
        except socket.timeout as exc:
            raise RuntimeError("timed out waiting for scrcpy raw video connection") from exc
        video_sock.settimeout(1.0)
        self.raw_video_socket = video_sock

        device_meta = self._read_exact_socket(video_sock, 64)
        device_name = device_meta.split(b"\0", 1)[0].decode("utf-8", "replace")
        codec_meta = self._read_exact_socket(video_sock, 12)
        codec_id, video_width, video_height = struct.unpack(">III", codec_meta)
        if codec_id != 0x68323634:
            raise RuntimeError(f"unsupported scrcpy raw video codec id=0x{codec_id:08x}")

        # Decode H.264 in ffmpeg, but keep the final JPEG conversion in the
        # existing bounded Python path. Direct MJPEG encoding on this device
        # can receive non-monotonic H.264 timestamps and exit unexpectedly.
        ffmpeg_cmd = [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-r",
            str(max(1, int(round(FRAME_FPS)))),
            "-i",
            "pipe:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"fps={max(1, min(12, int(round(FRAME_FPS))))}",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        self.ffmpeg = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self.ffmpeg.stdin is not None
        assert self.ffmpeg.stdout is not None
        assert self.ffmpeg.stderr is not None
        threading.Thread(target=self._log_stream, args=("ffmpeg", self.ffmpeg.stderr), daemon=True).start()
        threading.Thread(
            target=self._consume_ffmpeg_raw_frames,
            args=(video_width, video_height),
            name="scrcpy-rgb-decoder",
            daemon=True,
        ).start()

        self.buffer.set_error("")
        with self.video_pts_lock:
            self.video_pts_queue.clear()
        pending_config = b""
        logger.info("scrcpy connected: %s (%sx%s)", device_name, video_width, video_height)

        packet_config_flag = 1 << 63
        while not self.stop_event.is_set():
            header = self._read_exact_socket(video_sock, 12)
            pts_flags, packet_size = struct.unpack(">QI", header)
            if packet_size <= 0:
                continue
            payload = self._read_exact_socket(video_sock, packet_size)
            if pts_flags & packet_config_flag:
                pending_config = payload
                continue
            pts_ms = self._scrcpy_pts_to_ms(pts_flags)
            self._push_video_pts_ms(pts_ms)
            packet = pending_config + payload if pending_config else payload
            pending_config = b""
            if self.ffmpeg.poll() is not None:
                raise RuntimeError("ffmpeg exited while decoding scrcpy raw stream")
            try:
                self.ffmpeg.stdin.write(packet)
                self.ffmpeg.stdin.flush()
                with self.stats_lock:
                    self.stats["media_packets_written"] = int(self.stats.get("media_packets_written") or 0) + 1
                    self.stats["ffmpeg_stdin_bytes"] = int(self.stats.get("ffmpeg_stdin_bytes") or 0) + len(packet)
            except BrokenPipeError as exc:
                raise RuntimeError("ffmpeg stdin closed while decoding scrcpy raw stream") from exc

    def _cleanup(self) -> None:
        for sock in (self.raw_video_socket, self.raw_listen_socket):
            if sock:
                try:
                    sock.close()
                except OSError:
                    pass
        self.raw_video_socket = None
        self.raw_listen_socket = None
        if self.raw_socket_name:
            try:
                adb_cmd("reverse", "--remove", f"localabstract:{self.raw_socket_name}", timeout=2)
            except Exception:
                pass
            self.raw_socket_name = None
        for proc in (self.ffmpeg, self.source):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self.ffmpeg = None
        self.source = None


class Point(BaseModel):
    x: float
    y: float


class ActionRequest(BaseModel):
    kind: str
    start: Point
    end: Point
    before_ts_ms: float
    duration_ms: int = 0
    end_hold_ms: int = -1


class ExplainLatestRequest(BaseModel):
    question: str = SCREEN_DESCRIPTION_QUERY


class OutputLanguageRequest(BaseModel):
    output_language: Literal["Chinese", "English"]


@dataclass
class TouchDevice:
    path: str
    name: str
    x_min: int
    x_max: int
    y_min: int
    y_max: int


def action_focus_rect(width: int, height: int, point: Point | None) -> tuple[int, int, int, int] | None:
    if point is None or not math.isfinite(point.x) or not math.isfinite(point.y):
        return None
    box_width = min(width, max(1, round(width * DIFF_LOCAL_WIDTH_RATIO)))
    box_height = min(height, max(1, round(height * DIFF_LOCAL_HEIGHT_RATIO)))
    left = max(0, min(width - box_width, round(point.x * width - box_width / 2)))
    top = max(0, min(height - box_height, round(point.y * height - box_height / 2)))
    return left, top, left + box_width, top + box_height


def frame_diff_scores(a: Frame, b: Frame, focus: Point | None = None) -> dict[str, Any]:
    local_score: float | None = None
    local_rect: tuple[int, int, int, int] | None = None

    def mean_diff(left: Image.Image, right: Image.Image) -> float:
        difference = ImageChops.difference(left.resize((64, 64)), right.resize((64, 64)))
        return ImageStat.Stat(difference).mean[0]

    try:
        with Image.open(io.BytesIO(a.data)) as img_a, Image.open(io.BytesIO(b.data)) as img_b:
            left = img_a.convert("L")
            right = img_b.convert("L")
            global_score = mean_diff(left, right)
            local_rect = action_focus_rect(*left.size, focus)
            post_rect = action_focus_rect(*right.size, focus)
            if local_rect is not None and post_rect is not None:
                # Crop before downsampling so small changes near the touch
                # are not diluted by the rest of the screen.
                local_score = mean_diff(left.crop(local_rect), right.crop(post_rect))
    except Exception:
        global_score = 255.0 if a.data != b.data else 0.0
        local_score = None
        local_rect = None
    weighted_score = (
        (1.0 - DIFF_LOCAL_WEIGHT) * global_score + DIFF_LOCAL_WEIGHT * local_score
        if local_score is not None else global_score
    )
    # Retain the original global gate as well as the local-weighted gate.
    return {
        "diffScore": max(global_score, weighted_score),
        "globalDiffScore": global_score,
        "localDiffScore": local_score,
        "weightedDiffScore": weighted_score,
        "localRegion": list(local_rect) if local_rect is not None else None,
        "localWeight": DIFF_LOCAL_WEIGHT if local_score is not None else 0.0,
        "diffMethod": "max-global-local-weighted" if local_score is not None else "global-only",
    }


def jpeg_diff_score(a: Frame, b: Frame) -> float:
    return frame_diff_scores(a, b)["globalDiffScore"]


def frame_changed(a: Frame, b: Frame, focus: Point | None = None) -> tuple[bool, float]:
    diff = frame_diff_scores(a, b, focus)["diffScore"]
    return diff > max(DIFF_THRESHOLD, DIFF_NOISE_FLOOR), diff


def round_diff(diff: float | None) -> float | None:
    return round(diff, 6) if diff is not None else None


def model_timing_from_response(payload: dict[str, Any]) -> dict[str, Any]:
    def duration(key: str) -> float | None:
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return value if math.isfinite(value) and value >= 0 else None

    # llm_ms is synchronized model.generate + decode time, not request latency.
    return {
        "inferenceMs": duration("llm_ms"),
        "preprocessMs": duration("vision_encoder_ms"),
        "serverElapsedSec": duration("elapsed_sec"),
        "source": "llm_ms",
    }


def serialized_inference(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with self.inference_lock:
            return function(self, *args, **kwargs)
    return wrapped


class BridgeState:
    def __init__(self) -> None:
        self.inference_lock = threading.RLock()
        self.output_language = os.environ.get("PHONE_BRIDGE_OUTPUT_LANGUAGE", OUTPUT_LANGUAGE)
        answer_instruction(self.output_language)
        self.frames = FrameBuffer()
        self.reader = ScrcpyFrameReader(self.frames)
        self.device_width = 0
        self.device_height = 0
        self.last_context: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.touch_actions: deque[dict[str, Any]] = deque(maxlen=80)
        self.touch_condition = threading.Condition()
        self.touch_next_id = 1
        self.touch_listener: PhoneTouchListener | None = None
        self.touch_worker_thread: threading.Thread | None = None
        self.touch_stop_event = threading.Event()
        self.model_history: deque[dict[str, Any]] = deque(maxlen=max(1, MODEL_HISTORY_SIZE))
        self.model_history_next_id = 1
        self.model_history_lock = threading.Lock()
        self.touch_frame_cache: dict[int, Frame] = {}
        self.package_app_map = load_package_app_map()
        self.last_foreground_package = ""
        self.last_foreground_activity = ""
        self.last_foreground_app_name = ""
        self.last_context_reset: dict[str, Any] = {}
        self.foreground_cache: dict[str, Any] = {
            "package": "",
            "activity": "",
            "component": "",
            "appName": "",
            "source": "",
            "updatedAtMs": 0.0,
            "error": "not read yet",
        }
        self.foreground_cache_at_ms = 0.0
        self.foreground_lock = threading.Lock()
        self.ime_cache: dict[str, Any] = {
            "visible": False,
            "height": 0,
            "package": "",
            "signals": [],
            "source": "",
            "updatedAtMs": 0.0,
            "error": "not read yet",
        }
        self.ime_lock = threading.Lock()
        self.ime_thread: threading.Thread | None = None
        self.ime_stop_event = threading.Event()
        self.type_session: dict[str, Any] | None = None

    def refresh_device_size(self) -> None:
        self.device_width, self.device_height = parse_device_size()

    @serialized_inference
    def set_output_language(self, language: str) -> bool:
        answer_instruction(language)
        changed = language != self.output_language
        if changed:
            self.output_language = language
            self.last_context = None
        return changed

    def app_name_for_package(self, package: str) -> str:
        package = str(package or "").strip()
        if not package:
            return ""
        return self.package_app_map.get(package) or infer_app_name(package)

    def current_app_context(self, foreground: dict[str, Any] | None = None) -> dict[str, str]:
        if foreground is None:
            foreground = self.foreground_app()
        app_name = str(
            foreground.get("appName")
            or foreground.get("displayName")
            or foreground.get("package")
            or self.last_foreground_app_name
            or ""
        ).strip()
        return {"current_app": app_name}

    def prompt_context(self, foreground: dict[str, Any] | None = None) -> dict[str, Any]:
        current = self.current_app_context(foreground)
        previous_screen: str | None = None
        previous_action: str | None = None
        if isinstance(self.last_context, dict) and self.last_context.get("current_app") == current["current_app"]:
            previous_screen = self.last_context.get("previous_screen")
            previous_action = self.last_context.get("previous_action")
        return {
            "current_app": current["current_app"],
            "previous_screen": previous_screen,
            "previous_action": previous_action,
        }

    def _enrich_foreground_locked(self, foreground: dict[str, Any]) -> dict[str, Any]:
        foreground = dict(foreground)
        package = str(foreground.get("package") or "").strip()
        activity = str(foreground.get("activity") or "").strip()
        app_name = self.app_name_for_package(package)
        previous_package = self.last_foreground_package
        previous_activity = self.last_foreground_activity
        previous_app_name = self.last_foreground_app_name
        app_changed = bool(package and previous_package and package != previous_package)
        reset_info: dict[str, Any] | None = None
        if package and package != previous_package:
            if app_changed:
                reset_info = {
                    "reason": "foreground_app_changed",
                    "atMs": now_ms(),
                    "previousPackage": previous_package,
                    "previousAppName": previous_app_name,
                    "previousActivity": previous_activity,
                    "package": package,
                    "appName": app_name,
                    "activity": activity,
                }
                self.last_context_reset = reset_info
            self.last_foreground_package = package
            self.last_foreground_activity = activity
            self.last_foreground_app_name = app_name

        foreground.update({
            "appName": app_name,
            "displayName": app_name or package,
            "packageKnown": package in self.package_app_map if package else False,
            "appChanged": app_changed,
            "previousPackage": previous_package if app_changed else "",
            "previousAppName": previous_app_name if app_changed else "",
            "contextReset": reset_info,
            "lastContextReset": dict(self.last_context_reset) if self.last_context_reset else None,
            "packageAppMap": str(PACKAGE_APP_MAP_PATH),
        })
        if app_changed or (package and self.last_context is None):
            self.last_context = {
                "current_app": app_name,
                "previous_screen": None,
                "previous_action": None,
            }
        return foreground

    def foreground_app(self, *, force: bool = False) -> dict[str, Any]:
        with self.foreground_lock:
            if not force and now_ms() - self.foreground_cache_at_ms < 1000:
                return dict(self.foreground_cache)
            try:
                self.foreground_cache = self._enrich_foreground_locked(read_foreground_app())
            except Exception as exc:
                self.foreground_cache = self._enrich_foreground_locked({
                    "package": "",
                    "activity": "",
                    "component": "",
                    "source": "",
                    "updatedAtMs": now_ms(),
                    "error": str(exc),
                })
            self.foreground_cache_at_ms = now_ms()
            return dict(self.foreground_cache)

    def ime_status(self) -> dict[str, Any]:
        with self.ime_lock:
            status = dict(self.ime_cache)
        with self.touch_condition:
            status["typeSessionActive"] = self.type_session is not None
            if self.type_session:
                status["typeSessionStartedAtMs"] = self.type_session.get("startedAtMs")
        return status

    def _update_ime_cache(self, status: dict[str, Any]) -> None:
        with self.ime_lock:
            self.ime_cache = dict(status)

    def _is_keyboard_typing_active(self, start: Point | None = None, end: Point | None = None) -> bool:
        with self.ime_lock:
            ime = dict(self.ime_cache)
        if not bool(ime.get("visible")):
            return False
        if start is None or end is None:
            return True

        frame = ime.get("visibleFrame")
        device_height = max(1, self.device_height)
        device_width = max(1, self.device_width)
        if isinstance(frame, dict):
            top = float(frame.get("top") or 0) / device_height
            bottom = float(frame.get("bottom") or device_height) / device_height
            left = float(frame.get("left") or 0) / device_width
            right = float(frame.get("right") or device_width) / device_width
        else:
            # Fallback for IMEs that expose visibility but no bounds.
            height = int(ime.get("height") or 0)
            top = 1.0 - (height / device_height if height else 0.34)
            bottom = 1.0
            left = 0.0
            right = 1.0

        def inside(point: Point) -> bool:
            return left <= point.x <= right and top <= point.y <= bottom

        # Only touches wholly inside the IME are typing key events. Content
        # clicks, scrolls, and long presses above the keyboard remain normal
        # model actions even while the IME is visible.
        return inside(start) and inside(end)

    def map_point(self, point: Point) -> tuple[int, int]:
        x = max(0.0, min(1.0, point.x))
        y = max(0.0, min(1.0, point.y))
        return (
            int(round(x * self.device_width)),
            int(round(y * self.device_height)),
        )

    def action_text(self, action: ActionRequest) -> str:
        if action.kind == "type":
            return "type into the focused input field."
        sx = int(round(max(0.0, min(1.0, action.start.x)) * 1000))
        sy = int(round(max(0.0, min(1.0, action.start.y)) * 1000))
        ex = int(round(max(0.0, min(1.0, action.end.x)) * 1000))
        ey = int(round(max(0.0, min(1.0, action.end.y)) * 1000))
        if action.kind == "scroll":
            return f"scroll: start=(x={sx}, y={sy}), end=(x={ex}, y={ey})"
        if action.kind == "long_press":
            return f"long_press: x={sx}, y={sy}"
        return f"click: x={sx}, y={sy}"


    def classify_action(self, start: Point, end: Point, duration_ms: int) -> str:
        dx = (end.x - start.x) * self.device_width
        dy = (end.y - start.y) * self.device_height
        if (dx * dx + dy * dy) ** 0.5 >= TOUCH_MOVE_THRESHOLD_PX:
            return "scroll"
        if duration_ms >= 650:
            return "long_press"
        return "click"

    def normalized_1000(self, point: Point) -> tuple[int, int]:
        return (
            int(round(max(0.0, min(1.0, point.x)) * 1000)),
            int(round(max(0.0, min(1.0, point.y)) * 1000)),
        )

    def scroll_direction(self, action: ActionRequest) -> str:
        sx, sy = self.normalized_1000(action.start)
        ex, ey = self.normalized_1000(action.end)
        dx = ex - sx
        dy = ey - sy
        if abs(dx) > 1.4 * abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    def action_query(self, action: ActionRequest) -> str:
        sx, sy = self.normalized_1000(action.start)
        ex, ey = self.normalized_1000(action.end)
        return action_question(action.kind, {
            "x": sx, "y": sy,
            "start": {"x": sx, "y": sy},
            "end": {"x": ex, "y": ey},
            "direction": self.scroll_direction(action),
        }, self.output_language)

    def build_prompt_payload(
        self,
        action: ActionRequest | None,
        question: str | None = None,
        include_action_query: bool = True,
        foreground: dict[str, Any] | None = None,
        fixed_action_description: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = dict(context) if context is not None else self.prompt_context(foreground)
        self.last_context = context
        # Screen-only and locally explained system gestures have no model
        # action query. Normal actions use the exact two-query training form.
        action_text = self.action_query(action) if action is not None and include_action_query else None
        return {
            "context": context,
            "queries": build_queries(action_text, question if action is None else None, self.output_language),
        }


    def build_prompt_text(self, payload: dict[str, Any]) -> str:
        # Keep the live request identical to the canonical evaluator: one image
        # plus compact JSON serialization of the complete input object.
        return compact_json(payload)

    def parse_gui_response(self, raw_response: str) -> dict[str, Any]:
        cleaned = raw_response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        parsed: Any = None
        parsed_objects: list[dict[str, Any]] = []
        try:
            parsed = json.loads(cleaned)
        except Exception:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                except Exception:
                    parsed = None
        if isinstance(parsed, dict):
            parsed_objects.append(parsed)

        if not parsed_objects:
            decoder = json.JSONDecoder()
            index = 0
            while index < len(cleaned):
                start = cleaned.find("{", index)
                if start < 0:
                    break
                try:
                    obj, end = decoder.raw_decode(cleaned[start:])
                except Exception:
                    index = start + 1
                    continue
                if isinstance(obj, dict):
                    parsed_objects.append(obj)
                index = start + max(1, end)

        result: dict[str, Any] = {
            "current_page": "",
            "action_relevant_screen_info": "",
            "action_ui_target": None,
            "action_purpose": "",
            "action_ui_bbox": None,
        }
        seen_answer_ids: set[str] = set()
        for parsed_obj in parsed_objects:
            # A truncated outer array can still contain complete answer objects.
            if "id" in parsed_obj and "answer" in parsed_obj:
                parsed_obj = {"answers": [parsed_obj]}
            if "action_ui_bbox" in parsed_obj:
                result["action_ui_bbox"] = normalize_bbox(parsed_obj.get("action_ui_bbox"))
            for field in GUI_OUTPUT_FIELDS:
                if field in parsed_obj:
                    value = parsed_obj.get(field)
                    result[field] = None if field == "action_ui_target" and value is None else str(value).strip()
            answers = parsed_obj.get("answers", [])
            if isinstance(answers, list):
                for answer in answers:
                    if not isinstance(answer, dict):
                        continue
                    answer_id = str(answer.get("id") or "")
                    # Ignore unrequested IDs and repeated answers; in particular,
                    # screen-only inference can continue with invented s2, s3, ...
                    if answer_id:
                        if answer_id not in {"s1", "a1"} or answer_id in seen_answer_ids:
                            continue
                        seen_answer_ids.add(answer_id)
                    if "action_ui_bbox" in answer:
                        result["action_ui_bbox"] = normalize_bbox(answer.get("action_ui_bbox"))
                    for field in GUI_OUTPUT_FIELDS:
                        if field in answer:
                            value = answer.get(field)
                            result[field] = None if field == "action_ui_target" and value is None else str(value).strip()
                    answer_payload = answer.get("answer")
                    if isinstance(answer_payload, dict):
                        if "action_ui_bbox" in answer_payload:
                            result["action_ui_bbox"] = normalize_bbox(answer_payload.get("action_ui_bbox"))
                        for field in GUI_OUTPUT_FIELDS:
                            if field in answer_payload:
                                value = answer_payload.get(field)
                                result[field] = None if field == "action_ui_target" and value is None else str(value).strip()
                    elif answer_payload:
                        answer_type = str(answer.get("type", ""))
                        answer_id = str(answer.get("id", ""))
                        text = str(answer_payload).strip()
                        if answer_type == "screen_description" or answer_id == "s1":
                            result["current_page"] = result["current_page"] or text
                        elif answer_type in {"action_description", "action_desc"} or answer_id == "a1":
                            result["action_purpose"] = result["action_purpose"] or text
        if not any(result.get(field) for field in GUI_OUTPUT_FIELDS):
            result["current_page"] = cleaned[:1200]
        return result

    def normalize_gui_response(
        self,
        raw_response: str,
        fixed_action_description: str | None = None,
        force_no_action: bool = False,
    ) -> str:
        parsed = self.parse_gui_response(raw_response)
        if force_no_action:
            parsed["action_ui_target"] = None
            parsed["action_purpose"] = ""
        elif fixed_action_description is not None:
            parsed["action_ui_target"] = None
            parsed["action_purpose"] = fixed_action_description
        normalized = {
            "current_page": str(parsed.get("current_page") or "").strip(),
            "action_relevant_screen_info": str(parsed.get("action_relevant_screen_info") or "").strip(),
            "action_ui_target": (
                None
                if parsed.get("action_ui_target") is None
                else str(parsed.get("action_ui_target") or "").strip()
            ),
            "action_purpose": str(parsed.get("action_purpose") or "").strip(),
        }
        return compact_json(normalized)

    def response_context(
        self,
        raw_response: str,
        foreground: dict[str, Any] | None = None,
        action: ActionRequest | None = None,
    ) -> dict[str, Any]:
        parsed = self.parse_gui_response(raw_response)
        context: dict[str, Any] = {
            **self.current_app_context(foreground),
            "previous_screen": None,
            "previous_action": None,
        }
        current_page = str(parsed.get("current_page") or "").strip()
        action_target = parsed.get("action_ui_target")
        action_purpose = str(parsed.get("action_purpose") or "").strip()
        target_text = str(action_target or "").strip()
        english = self.output_language == "English"
        previous_action = ""
        if action and action.kind == "type" and target_text:
            previous_action = f"Type into {target_text}" if english else f"在{target_text}中输入"
        elif action and action.kind == "scroll" and target_text:
            previous_action = f"Scroll {target_text}" if english else f"滑动{target_text}"
        elif action and action.kind == "long_press" and target_text:
            previous_action = f"Long-press {target_text}" if english else f"长按{target_text}"
        elif action and action.kind in {"press_enter", "press_back", "press_home"}:
            previous_action = {
                "press_enter": "Press Enter" if english else "按下回车键",
                "press_back": "Press Back" if english else "按下返回键",
                "press_home": "Press Home" if english else "按下主页键",
            }[action.kind]
        elif target_text:
            previous_action = f"Click {target_text}" if english else f"点击{target_text}"
        if action_purpose:
            previous_action = ("; " if english else "；").join(
                part for part in [previous_action, action_purpose] if part
            ).strip()
        if previous_action and previous_action[-1] not in "。！？.!?":
            previous_action += "." if english else "。"
        if current_page:
            context["previous_screen"] = current_page[:500]
        if previous_action:
            context["previous_action"] = previous_action[:500]
        return context


    def fixed_system_gesture_action_desc(self, action: ActionRequest) -> str | None:
        """vivo gesture-navigation rules; other systems need their own adaptation."""
        if action.kind != "scroll":
            return None
        english = self.output_language == "English"
        sx = max(0.0, min(1.0, action.start.x))
        sy = max(0.0, min(1.0, action.start.y))
        ex = max(0.0, min(1.0, action.end.x))
        ey = max(0.0, min(1.0, action.end.y))
        dx = ex - sx
        dy = ey - sy

        if sx <= SYSTEM_GESTURE_EDGE_X and dx >= SYSTEM_GESTURE_INWARD_MIN_DX:
            return "Go back to the previous page" if english else "返回上一页面"
        if sx >= 1.0 - SYSTEM_GESTURE_EDGE_X and dx <= -SYSTEM_GESTURE_INWARD_MIN_DX:
            return "Go back to the previous page" if english else "返回上一页面"
        if sy >= SYSTEM_GESTURE_BOTTOM_Y and dy <= -SYSTEM_GESTURE_UP_MIN_DY:
            hold_ms = int(action.end_hold_ms if action.end_hold_ms >= 0 else 0)
            if hold_ms >= SYSTEM_GESTURE_HOLD_MS:
                return "Open recent apps" if english else "打开后台应用进程管理"
            return "Return to the home screen" if english else "返回home桌面"
        return None

    def frame_meta(self, frame: Frame) -> dict[str, Any]:
        return {
            "id": frame.id,
            "capturedAtMs": round(frame.captured_at_ms, 3),
            "deviceTsMs": round(frame.device_ts_ms, 3) if frame.device_ts_ms is not None else None,
            "size": f"{frame.width}x{frame.height}",
        }

    def frame_timestamps_are_device_clock(self) -> bool:
        latest = self.frames.latest()
        return bool(latest and latest.device_ts_ms is not None)

    def wait_changed_frame(
        self,
        before: Frame,
        *,
        focus: Point | None = None,
        min_captured_at_ms: float | None = None,
        max_captured_at_ms: float | None = None,
        min_device_ts_ms: float | None = None,
        max_device_ts_ms: float | None = None,
        timeout_sec: float = POST_ACTION_DELAY_SEC,
    ) -> tuple[Frame | None, dict[str, Any]]:
        deadline = time.time() + max(0.0, timeout_sec)
        last_seen_id = before.id
        best_frame: Frame | None = None
        best_diff = -1.0
        best_scores: dict[str, Any] = {}
        checked_frames = 0
        skipped_no_ts = 0
        skipped_before_window = 0
        skipped_after_window = 0
        window_crossed = False

        def window_value(frame: Frame) -> float | None:
            if min_device_ts_ms is not None or max_device_ts_ms is not None:
                return frame.device_ts_ms
            return frame.captured_at_ms

        def is_before_window(value: float) -> bool:
            if min_device_ts_ms is not None or max_device_ts_ms is not None:
                return min_device_ts_ms is not None and value < min_device_ts_ms
            return min_captured_at_ms is not None and value < min_captured_at_ms

        def is_after_window(value: float) -> bool:
            if min_device_ts_ms is not None or max_device_ts_ms is not None:
                return max_device_ts_ms is not None and value > max_device_ts_ms
            return max_captured_at_ms is not None and value > max_captured_at_ms

        def debug(reason: str, changed: bool) -> dict[str, Any]:
            return {
                "changed": changed,
                "reason": reason,
                "diffScore": round_diff(best_diff) if best_frame else None,
                "globalDiffScore": round_diff(best_scores.get("globalDiffScore")),
                "localDiffScore": round_diff(best_scores.get("localDiffScore")),
                "weightedDiffScore": round_diff(best_scores.get("weightedDiffScore")),
                "localRegion": best_scores.get("localRegion"),
                "localWeight": best_scores.get("localWeight", 0.0),
                "diffMethod": best_scores.get("diffMethod"),
                "focusPoint": {"x": focus.x, "y": focus.y} if focus is not None else None,
                "diffThreshold": DIFF_THRESHOLD,
                "effectiveDiffThreshold": max(DIFF_THRESHOLD, DIFF_NOISE_FLOOR),
                "diffNoiseFloor": DIFF_NOISE_FLOOR,
                "checkedFrames": checked_frames,
                "skippedNoTimestampFrames": skipped_no_ts,
                "skippedBeforeWindowFrames": skipped_before_window,
                "skippedAfterWindowFrames": skipped_after_window,
                "lastSeenFrameId": last_seen_id,
                "beforeFrame": self.frame_meta(before),
                "postFrame": self.frame_meta(best_frame) if best_frame else None,
                "window": {
                    "minCapturedAtMs": round(min_captured_at_ms, 3) if min_captured_at_ms is not None else None,
                    "maxCapturedAtMs": round(max_captured_at_ms, 3) if max_captured_at_ms is not None else None,
                    "minDeviceTsMs": round(min_device_ts_ms, 3) if min_device_ts_ms is not None else None,
                    "maxDeviceTsMs": round(max_device_ts_ms, 3) if max_device_ts_ms is not None else None,
                    "timeoutMs": round(max(0.0, timeout_sec) * 1000.0, 1),
                },
            }

        while True:
            for frame in self.frames.frames_after(last_seen_id):
                last_seen_id = max(last_seen_id, frame.id)
                value = window_value(frame)
                if value is None:
                    skipped_no_ts += 1
                    continue
                if is_before_window(value):
                    skipped_before_window += 1
                    continue
                if is_after_window(value):
                    skipped_after_window += 1
                    window_crossed = True
                    continue

                checked_frames += 1
                scores = frame_diff_scores(before, frame, focus)
                diff = scores["diffScore"]
                changed = diff > max(DIFF_THRESHOLD, DIFF_NOISE_FLOOR)
                if diff > best_diff:
                    best_frame = frame
                    best_diff = diff
                    best_scores = scores
                if changed:
                    return frame, debug("first-changed-frame-in-post-window", True)

            if window_crossed:
                return None, debug("post-window-ended-before-change", False)

            remaining = deadline - time.time()
            if remaining <= 0:
                return None, debug("timeout-before-change", False)

            self.frames.wait_next(last_seen_id, timeout_sec=remaining)


    def call_vlm(
        self,
        frame: Frame,
        prompt: str,
        debug: dict[str, Any],
        image_data_url: str | None = None,
        model_input: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        request_debug = dict(debug)
        request_debug["promptVersion"] = PROMPT_VERSION
        if model_input is not None:
            request_debug["modelInput"] = model_input
        response = requests.post(
            TELL_GENERATE_URL,
            json={
                "image": image_data_url or frame.data_url,
                "input": model_input,
                "prompt": prompt,
                "downsample_mode": "16x",
                "enable_thinking": False,
                "max_new_tokens": max(1, min(4096, MAX_NEW_TOKENS)),
                "temperature": 0,
                "debug": request_debug,
            },
            timeout=180,
        )
        response.raise_for_status()
        payload = response.json()
        debug["modelTiming"] = model_timing_from_response(payload)
        raw = str(payload.get("response", ""))
        return {"raw": raw, "payload": payload}

    def add_model_history(
        self,
        *,
        source: str,
        model_input: dict[str, Any],
        model_input_image: str,
        prompt: str,
        response: str,
        debug: dict[str, Any],
        foreground: dict[str, Any] | None = None,
        ok: bool = True,
        error: str = "",
    ) -> dict[str, Any]:
        with self.model_history_lock:
            record = {
                "id": self.model_history_next_id,
                "ts": now_ms(),
                "source": source,
                "ok": ok,
                "error": error,
                "modelInput": model_input,
                "modelInputImage": model_input_image,
                "modelInputThumb": thumbnail_data_url(model_input_image),
                "prompt": prompt,
                "response": response,
                "debug": debug,
                "foreground": dict(foreground) if foreground else None,
            }
            self.model_history_next_id += 1
            self.model_history.appendleft(record)
            return dict(record)

    def recent_model_history(self, limit: int = 30, include_images: bool = True) -> list[dict[str, Any]]:
        with self.model_history_lock:
            records = []
            for item in list(self.model_history)[:limit]:
                record = dict(item)
                if not include_images:
                    record.pop("modelInputImage", None)
                records.append(record)
            return records

    def model_history_record(self, history_id: int) -> dict[str, Any] | None:
        with self.model_history_lock:
            for item in self.model_history:
                if int(item.get("id", 0)) == history_id:
                    return dict(item)
        return None

    def clear_model_cache(self) -> dict[str, Any]:
        with self.model_history_lock:
            cleared_history = len(self.model_history)
            self.model_history.clear()
            self.model_history_next_id = 1
        with self.touch_condition:
            cleared_touch_actions = len(self.touch_actions)
            self.touch_actions.clear()
            self.touch_frame_cache.clear()
            self.type_session = None
            self.touch_condition.notify_all()
        self.last_context = None
        return {
            "clearedHistory": cleared_history,
            "clearedTouchActions": cleared_touch_actions,
            "context": None,
        }

    def start_touch_services(self) -> None:
        if not TOUCH_LISTENER_ENABLED:
            return
        self.touch_stop_event.clear()
        self.ime_stop_event.clear()
        if TOUCH_AUTO_ANALYZE and (not self.touch_worker_thread or not self.touch_worker_thread.is_alive()):
            self.touch_worker_thread = threading.Thread(target=self._touch_worker_loop, name="phone-touch-vlm-worker", daemon=True)
            self.touch_worker_thread.start()
        if not self.ime_thread or not self.ime_thread.is_alive():
            self.ime_thread = threading.Thread(target=self._ime_monitor_loop, name="phone-ime-monitor", daemon=True)
            self.ime_thread.start()
        if not self.touch_listener:
            self.touch_listener = PhoneTouchListener(self)
        self.touch_listener.start()

    def stop_touch_services(self) -> None:
        self.touch_stop_event.set()
        self.ime_stop_event.set()
        with self.touch_condition:
            self.touch_condition.notify_all()
        if self.touch_listener:
            self.touch_listener.stop()

    def _ime_monitor_loop(self) -> None:
        last_visible: bool | None = None
        while not self.ime_stop_event.is_set():
            try:
                status = read_ime_state()
                self._update_ime_cache(status)
                visible = bool(status.get("visible"))
                if last_visible is None:
                    if visible:
                        self._start_type_session(status)
                elif visible and not last_visible:
                    self._start_type_session(status)
                elif visible:
                    self._refresh_type_session_visible_frame(status)
                elif last_visible and not visible:
                    self._finish_type_session(status)
                last_visible = visible
            except Exception as exc:
                self._update_ime_cache({
                    "visible": False,
                    "height": 0,
                    "package": "",
                    "signals": [],
                    "source": "dumpsys window",
                    "updatedAtMs": now_ms(),
                    "error": str(exc),
                })
            self.ime_stop_event.wait(timeout=max(0.05, IME_POLL_SEC))

    def _start_type_session(self, ime_status: dict[str, Any]) -> None:
        frame = self.frames.latest()
        with self.touch_condition:
            if self.type_session is not None:
                return
            self.type_session = {
                "startedAtMs": ime_status.get("updatedAtMs", now_ms()),
                "openIme": dict(ime_status),
                "startFrame": self.frame_meta(frame) if frame else None,
                "startFrameObject": frame,
                "lastVisibleFrame": self.frame_meta(frame) if frame else None,
                "lastVisibleFrameObject": frame,
                "lastVisibleIme": dict(ime_status),
                "lastVisibleUpdatedAtMs": ime_status.get("updatedAtMs", now_ms()),
            }
            self.touch_condition.notify_all()

    def mark_type_session_external_touch(self, point: Point, started_at_ms: float) -> None:
        """Mark a non-keyboard touch before the IME monitor can observe its close."""
        if self._is_keyboard_typing_active(point, point):
            return
        with self.touch_condition:
            if self.type_session is not None:
                self.type_session["externalActionStartedAtMs"] = started_at_ms
                self.type_session["externalActionKind"] = "external-ui-pending"

    def _refresh_type_session_visible_frame(self, ime_status: dict[str, Any]) -> None:
        frame = self.frames.latest()
        with self.touch_condition:
            if self.type_session is None:
                return
            self.type_session["lastVisibleIme"] = dict(ime_status)
            self.type_session["lastVisibleUpdatedAtMs"] = ime_status.get("updatedAtMs", now_ms())
            if frame:
                self.type_session["lastVisibleFrame"] = self.frame_meta(frame)
                self.type_session["lastVisibleFrameObject"] = frame
            self.touch_condition.notify_all()

    def _finish_type_session(self, ime_status: dict[str, Any]) -> None:
        with self.touch_condition:
            session = self.type_session
            self.type_session = None
            self.touch_condition.notify_all()
        if not session:
            return
        frame = session.get("lastVisibleFrameObject")
        if not isinstance(frame, Frame):
            closed_at_ms = float(ime_status.get("updatedAtMs") or now_ms())
            frame = self.frames.before(closed_at_ms) or self.frames.latest()
        if not frame:
            return
        self.add_type_action(session, ime_status, frame)

    def add_type_action(
        self,
        session: dict[str, Any],
        close_ime_status: dict[str, Any],
        frame: Frame,
    ) -> dict[str, Any]:
        started_at_ms = float(session.get("startedAtMs") or frame.captured_at_ms)
        ended_at_ms = float(close_ime_status.get("updatedAtMs") or frame.captured_at_ms)
        baseline = session.get("startFrameObject")
        changed = False
        diff_score: float | None = None
        if isinstance(baseline, Frame):
            changed, diff_score = frame_changed(baseline, frame)

        external_action_at = (
            session.get("externalActionStartedAtMs")
            or session.get("externalActionHandledAtMs")
        )
        external_action_close = False
        if external_action_at is not None:
            try:
                external_action_close = (
                    ended_at_ms >= float(external_action_at)
                    and ended_at_ms - float(external_action_at) <= 1500.0
                )
            except (TypeError, ValueError):
                external_action_close = False
        if external_action_close:
            changed = False
            reason = "external-ui-action-handled-keyboard-close"
        elif not isinstance(baseline, Frame):
            reason = "type-baseline-missing"
        elif changed:
            reason = "ime-visible-frame-changed"
        else:
            reason = "ime-visible-frame-unchanged"

        action_point = Point(x=0.5, y=0.5)
        foreground = self.foreground_app(force=True)
        change_gate = {
            "changed": changed,
            "reason": reason,
            "diffScore": round_diff(diff_score),
            "diffThreshold": DIFF_THRESHOLD,
            "effectiveDiffThreshold": max(DIFF_THRESHOLD, DIFF_NOISE_FLOOR),
            "diffNoiseFloor": DIFF_NOISE_FLOOR,
            "checkedFrames": 1 if isinstance(baseline, Frame) else 0,
            "beforeFrame": session.get("startFrame"),
            "postFrame": self.frame_meta(frame),
            "modelFrameSource": "last-ime-visible-frame-before-hide",
            "externalActionKind": session.get("externalActionKind"),
            "window": {
                "imeOpenedAtMs": round(started_at_ms, 3),
                "imeClosedAtMs": round(ended_at_ms, 3),
                "lastImeVisibleAtMs": round(float(session.get("lastVisibleUpdatedAtMs") or 0.0), 3),
                "frameCapturedAtMs": round(frame.captured_at_ms, 3),
            },
        }
        with self.touch_condition:
            record_id = self.touch_next_id
            record = {
                "id": record_id,
                "source": "phone-keyboard",
                "kind": "type",
                "start": {"x": action_point.x, "y": action_point.y},
                "end": {"x": action_point.x, "y": action_point.y},
                "durationMs": max(0, int(round(ended_at_ms - started_at_ms))),
                "endHoldMs": -1,
                "startedAtMs": started_at_ms,
                "endedAtMs": ended_at_ms,
                "timestampSource": "server-monotonic-now-ms",
                "startedReadAtMs": None,
                "endedReadAtMs": None,
                "state": "queued" if TOUCH_AUTO_ANALYZE and changed else "captured",
                "autoAnalyze": TOUCH_AUTO_ANALYZE,
                "createdAtMs": now_ms(),
                "changed": changed,
                "sentToModel": bool(TOUCH_AUTO_ANALYZE and changed),
                "diffScore": round_diff(diff_score),
                "changeGate": change_gate,
                "modelFrameSource": "last-ime-visible-frame-before-hide",
                "modelFrameCapturedAtMs": round(frame.captured_at_ms, 3),
                "analysisBeforeTsMs": round(frame.captured_at_ms, 3),
                "typeTextSource": "visible-input-field-ocr",
                "foreground": foreground,
                "ime": {
                    "open": session.get("openIme"),
                    "lastVisible": session.get("lastVisibleIme"),
                    "close": dict(close_ime_status),
                },
                "error": "",
            }
            if not changed:
                record["state"] = "skipped"
                record["completedAtMs"] = now_ms()
                record["error"] = "No visible screen change after keyboard input"
            self.touch_next_id += 1
            self.touch_actions.appendleft(record)
            if changed and TOUCH_AUTO_ANALYZE:
                self.touch_frame_cache[record_id] = frame
            self.touch_condition.notify_all()
            return dict(record)

    def add_keyboard_suppressed_touch_action(
        self,
        kind: str,
        start: Point,
        end: Point,
        started_at_ms: float,
        ended_at_ms: float,
        timestamp_source: str,
        started_read_at_ms: float | None,
        ended_read_at_ms: float | None,
        end_hold_ms: int,
    ) -> dict[str, Any]:
        duration_ms = max(0, int(round(ended_at_ms - started_at_ms)))
        keyboard_status = self.ime_status()
        foreground = self.foreground_app()
        with self.touch_condition:
            record_id = self.touch_next_id
            record = {
                "id": record_id,
                "source": "phone-touch",
                "kind": kind,
                "start": {"x": start.x, "y": start.y},
                "end": {"x": end.x, "y": end.y},
                "durationMs": duration_ms,
                "endHoldMs": end_hold_ms,
                "startedAtMs": started_at_ms,
                "endedAtMs": ended_at_ms,
                "timestampSource": timestamp_source,
                "startedReadAtMs": started_read_at_ms,
                "endedReadAtMs": ended_read_at_ms,
                "state": "keyboard_suppressed",
                "autoAnalyze": TOUCH_AUTO_ANALYZE,
                "createdAtMs": now_ms(),
                "changed": False,
                "sentToModel": False,
                "diffScore": None,
                "foreground": foreground,
                "keyboard": self.ime_status(),
                "keyboardRegion": keyboard_status.get("visibleFrame"),
                "suppressionReason": "touch_inside_ime_region",
                "error": "keyboard visible; deferred to type action on IME close",
                "completedAtMs": now_ms(),
            }
            self.touch_next_id += 1
            self.touch_actions.appendleft(record)
            self.touch_condition.notify_all()
            return dict(record)

    def add_phone_touch_action(
        self,
        start: Point,
        end: Point,
        started_at_ms: float,
        ended_at_ms: float,
        start_frame: Frame | None = None,
        timestamp_source: str = "server-monotonic-now-ms",
        started_read_at_ms: float | None = None,
        ended_read_at_ms: float | None = None,
        end_hold_ms: int = -1,
        start_foreground: dict[str, Any] | None = None,
        start_context: dict[str, Any] | None = None,
        start_context_language: str | None = None,
    ) -> dict[str, Any]:
        timestamp_fallback: dict[str, Any] | None = None
        # Frame arrival timestamps and touch read timestamps are both created
        # by this bridge process. scrcpy PTS and getevent timestamps can have
        # different origins after a device/server restart, so never compare
        # those clocks for action/frame selection.
        if (
            timestamp_source == "android-getevent-device-ms"
            and started_read_at_ms is not None
            and ended_read_at_ms is not None
        ):
            timestamp_fallback = {
                "reason": "host_monotonic_clock_for_frame_arrival_sync",
                "originalTimestampSource": timestamp_source,
                "originalStartedAtMs": started_at_ms,
                "originalEndedAtMs": ended_at_ms,
                "fallbackTimestampSource": "server-monotonic-now-ms",
                "fallbackStartedAtMs": started_read_at_ms,
                "fallbackEndedAtMs": ended_read_at_ms,
            }
            started_at_ms = started_read_at_ms
            ended_at_ms = ended_read_at_ms
            timestamp_source = "server-monotonic-now-ms"
        duration_ms = max(0, int(round(ended_at_ms - started_at_ms)))
        kind = self.classify_action(start, end, duration_ms)
        foreground = dict(start_foreground) if start_foreground is not None else self.foreground_app()
        context = dict(start_context) if start_context is not None else self.prompt_context(foreground)
        if self._is_keyboard_typing_active(start, end):
            return self.add_keyboard_suppressed_touch_action(
                kind,
                start,
                end,
                started_at_ms,
                ended_at_ms,
                timestamp_source,
                started_read_at_ms,
                ended_read_at_ms,
                end_hold_ms,
            )
        # A touch outside the IME is a normal UI action. If it closes the
        # keyboard, the IME monitor must not emit a second synthetic `type`
        # action for the same user gesture.
        with self.touch_condition:
            if self.type_session is not None:
                self.type_session["externalActionHandledAtMs"] = ended_at_ms
                self.type_session["externalActionKind"] = kind
        # Always select the model image against Frame.captured_at_ms, which
        # uses the same bridge clock as startedReadAtMs/endedReadAtMs.
        sync_started_at_ms = started_read_at_ms or started_at_ms
        start_frame = start_frame or self.frames.before(sync_started_at_ms) or self.frames.latest()
        if timestamp_source == "android-getevent-device-ms" and started_read_at_ms is not None:
            started_at_ms = started_read_at_ms
            ended_at_ms = ended_read_at_ms or ended_at_ms
            timestamp_source = "server-monotonic-now-ms"
        if TOUCH_AUTO_ANALYZE:
            initial_state = "capturing_post" if start_frame else "skipped"
        else:
            initial_state = "captured"
        with self.touch_condition:
            record_id = self.touch_next_id
            record = {
                "id": record_id,
                "source": "phone-touch",
                "kind": kind,
                "start": {"x": start.x, "y": start.y},
                "end": {"x": end.x, "y": end.y},
                "durationMs": duration_ms,
                "endHoldMs": end_hold_ms,
                "startedAtMs": started_at_ms,
                "endedAtMs": ended_at_ms,
                "timestampSource": timestamp_source,
                "timestampFallback": timestamp_fallback,
                "startedReadAtMs": started_read_at_ms,
                "endedReadAtMs": ended_read_at_ms,
                "state": initial_state,
                "autoAnalyze": TOUCH_AUTO_ANALYZE,
                "createdAtMs": now_ms(),
                "changed": None,
                "sentToModel": False,
                "foreground": foreground,
                "preActionContext": context,
                "preActionContextLanguage": start_context_language or self.output_language,
                "error": "" if start_frame or not TOUCH_AUTO_ANALYZE else "No buffered pre-action frame yet",
                "completedAtMs": now_ms() if TOUCH_AUTO_ANALYZE and not start_frame else None,
            }
            self.touch_next_id += 1
            self.touch_actions.appendleft(record)
            if start_frame:
                self.touch_frame_cache[record_id] = start_frame
            active_ids = {int(item.get("id", 0)) for item in self.touch_actions}
            for cached_id in list(self.touch_frame_cache):
                if cached_id not in active_ids:
                    self.touch_frame_cache.pop(cached_id, None)
            self.touch_condition.notify_all()
            result = dict(record)
        if TOUCH_AUTO_ANALYZE and start_frame:
            threading.Thread(
                target=self._capture_touch_post_change,
                args=(record_id, start_frame, ended_at_ms, timestamp_source, start),
                name=f"phone-touch-post-capture-{record_id}",
                daemon=True,
            ).start()
        return result

    def _capture_touch_post_change(
        self,
        record_id: int,
        before: Frame,
        ended_at_ms: float,
        timestamp_source: str,
        focus: Point,
    ) -> None:
        window_ms = POST_ACTION_DELAY_SEC * 1000.0
        changed_frame, change_gate = self.wait_changed_frame(
            before,
            focus=focus,
            min_captured_at_ms=ended_at_ms,
            max_captured_at_ms=ended_at_ms + window_ms,
            timeout_sec=POST_ACTION_DELAY_SEC,
        )
        with self.touch_condition:
            record = next((item for item in self.touch_actions if int(item.get("id", 0)) == record_id), None)
            if not record:
                return
            record["changeGate"] = change_gate
            record["changed"] = bool(changed_frame)
            record["diffScore"] = change_gate.get("diffScore")
            record["postFrame"] = change_gate.get("postFrame")
            record["sentToModel"] = bool(changed_frame)
            if changed_frame:
                record["state"] = "queued"
                record["queuedAtMs"] = now_ms()
            else:
                record["state"] = "skipped"
                record["completedAtMs"] = now_ms()
                self.touch_frame_cache.pop(record_id, None)
            self.touch_condition.notify_all()

    def recent_touch_actions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.touch_condition:
            return [dict(item) for item in list(self.touch_actions)[:limit]]

    def _next_queued_touch_action(self) -> dict[str, Any] | None:
        for item in reversed(self.touch_actions):
            if item.get("state") == "queued":
                return item
        return None

    def _touch_worker_loop(self) -> None:
        while not self.touch_stop_event.is_set():
            with self.touch_condition:
                record = self._next_queued_touch_action()
                if not record:
                    self.touch_condition.wait(timeout=1.0)
                    continue
                record["state"] = "running"
            try:
                selected_frame = self.touch_frame_cache.pop(int(record["id"]), None)
                selection_reason = str(record.get("modelFrameSource") or "")
                if not selection_reason:
                    selection_reason = "queued-touch-start-frame" if selected_frame else "latest-frame-before-action-start"
                timestamp_source = str(record.get("timestampSource") or "server-monotonic-now-ms")
                if selected_frame is None:
                    fallback_ts = float(record.get("analysisBeforeTsMs") or record["startedAtMs"])
                    fallback_frame = self.frames.before(fallback_ts) or self.frames.latest()
                    if fallback_frame:
                        selected_frame = fallback_frame
                        selection_reason = "latest-host-clock-frame-before-touch"
                analysis_before_ts_ms = float(
                    record.get("analysisBeforeTsMs")
                    or (selected_frame.captured_at_ms if selected_frame else record["startedAtMs"])
                )
                action_req = ActionRequest(
                    kind=str(record["kind"]),
                    start=Point(**record["start"]),
                    end=Point(**record["end"]),
                    before_ts_ms=analysis_before_ts_ms,
                    duration_ms=int(record["durationMs"]),
                    end_hold_ms=int(record.get("endHoldMs", -1)),
                )
                result = self.analyze_external_action(
                    action_req,
                    source=str(record.get("source") or "phone-touch"),
                    action_id=record["id"],
                    selected_frame=selected_frame,
                    selection_reason=selection_reason,
                    timestamp_source=timestamp_source,
                    timestamp_debug={
                        "startedReadAtMs": record.get("startedReadAtMs"),
                        "endedReadAtMs": record.get("endedReadAtMs"),
                        "timestampFallback": record.get("timestampFallback"),
                        "ime": record.get("ime"),
                    },
                    change_debug=record.get("changeGate") if isinstance(record.get("changeGate"), dict) else None,
                    foreground=record.get("foreground") if isinstance(record.get("foreground"), dict) else None,
                    context=record.get("preActionContext") if isinstance(record.get("preActionContext"), dict) else None,
                    context_language=record.get("preActionContextLanguage"),
                )
                with self.touch_condition:
                    record.update({
                        "state": "done" if result.get("ok") else "error",
                        "historyId": result.get("historyId"),
                        "modelInput": result.get("modelInput", {}),
                        "modelInputImage": result.get("modelInputImage", ""),
                        "prompt": result.get("prompt", ""),
                        "debug": result.get("debug", {}),
                        "response": result.get("response", ""),
                        "error": result.get("error", ""),
                        "context": result.get("context"),
                        "sentToModel": bool(result.get("sentToModel", True)),
                        "changed": bool(result.get("changed", record.get("changed", True))),
                        "diffScore": result.get("diffScore", record.get("diffScore")),
                        "foreground": result.get("foreground", record.get("foreground")),
                        "completedAtMs": now_ms(),
                    })
                    self.touch_condition.notify_all()
            except Exception as exc:
                with self.touch_condition:
                    record["state"] = "error"
                    record["error"] = str(exc)
                    record["completedAtMs"] = now_ms()
                    self.touch_condition.notify_all()

    @serialized_inference
    def analyze_external_action(
        self,
        action_req: ActionRequest,
        source: str,
        action_id: int | None = None,
        selected_frame: Frame | None = None,
        selection_reason: str | None = None,
        timestamp_source: str = "server-monotonic-now-ms",
        timestamp_debug: dict[str, Any] | None = None,
        change_debug: dict[str, Any] | None = None,
        foreground: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        context_language: str | None = None,
    ) -> dict[str, Any]:
        frame = selected_frame or self.frames.before(action_req.before_ts_ms) or self.frames.latest()
        if not frame:
            raise HTTPException(status_code=503, detail="No frame yet")

        sx, sy = self.map_point(action_req.start)
        ex, ey = self.map_point(action_req.end)
        foreground_info = dict(foreground) if foreground else self.foreground_app(force=True)
        if context is not None and context_language is not None and context_language != self.output_language:
            context = {
                **self.current_app_context(foreground_info),
                "previous_screen": None,
                "previous_action": None,
            }
        fixed_action_desc = self.fixed_system_gesture_action_desc(action_req)
        prompt_payload = self.build_prompt_payload(
            action_req,
            include_action_query=fixed_action_desc is None,
            foreground=foreground_info,
            fixed_action_description=fixed_action_desc,
            context=context,
        )
        prompt = self.build_prompt_text(prompt_payload)
        # Store the same raw image sent to the VLM. The browser draws the
        # action marker and bbox as a reversible overlay, so hiding it never
        # changes the model input or duplicates a second full-size image.
        display_image = frame.data_url
        debug = {
            "actionId": action_id,
            "actionText": self.action_text(action_req),
            "timestampSource": timestamp_source,
            "timestampDebug": timestamp_debug or {},
            "frame": {
                "id": frame.id,
                "capturedAtMs": frame.captured_at_ms,
                "deviceTsMs": round(frame.device_ts_ms, 3) if frame.device_ts_ms is not None else None,
                "ageAtActionStartMs": round(action_req.before_ts_ms - frame.captured_at_ms, 1) if timestamp_source != "android-getevent-device-ms" else None,
                "offsetFromActionStartMs": round(frame.captured_at_ms - action_req.before_ts_ms, 1) if timestamp_source != "android-getevent-device-ms" else None,
                "deviceAgeAtActionStartMs": round(action_req.before_ts_ms - frame.device_ts_ms, 1) if frame.device_ts_ms is not None else None,
                "deviceOffsetFromActionStartMs": round(frame.device_ts_ms - action_req.before_ts_ms, 1) if frame.device_ts_ms is not None else None,
                "selection": selection_reason or ("queued-touch-start-frame" if selected_frame else "latest-frame-before-action-start"),
                "ageNowMs": round(now_ms() - frame.captured_at_ms, 1),
                "size": f"{frame.width}x{frame.height}",
            },
            "promptVersion": PROMPT_VERSION,
            "deviceStart": {"x": sx, "y": sy},
            "deviceEnd": {"x": ex, "y": ey},
            "deviceSize": {"width": self.device_width, "height": self.device_height},
            "adbInjected": False,
            "source": source,
            "foreground": foreground_info,
            "vlmImage": "raw-frame",
            "displayImage": "browser-overlay-on-raw-frame",
            "fixedActionDescription": fixed_action_desc,
            "actionDescriptionSource": "system-gesture-rule" if fixed_action_desc else "vlm",
            "changeGate": change_debug,
            "systemGesture": {
                "endHoldMs": action_req.end_hold_ms,
                "holdThresholdMs": SYSTEM_GESTURE_HOLD_MS,
                "edgeX": SYSTEM_GESTURE_EDGE_X,
                "bottomY": SYSTEM_GESTURE_BOTTOM_Y,
                "upMinDy": SYSTEM_GESTURE_UP_MIN_DY,
            },
        }
        result = self.call_vlm(frame, prompt, debug, model_input=prompt_payload)
        parsed_result = self.parse_gui_response(result["raw"])
        debug["actionUiBbox"] = None if fixed_action_desc else parsed_result.get("action_ui_bbox")
        response = self.normalize_gui_response(result["raw"], fixed_action_desc)
        debug["modelRawResponse"] = result["raw"]
        self.last_context = self.response_context(response, foreground_info, action_req)
        history = self.add_model_history(
            source=source,
            model_input=prompt_payload,
            model_input_image=display_image,
            prompt=prompt,
            response=response,
            debug=debug,
            foreground=foreground_info,
        )
        return {
            "ok": True,
            "historyId": history["id"],
            "modelInput": prompt_payload,
            "modelInputImage": display_image,
            "prompt": prompt,
            "debug": debug,
            "response": response,
            "image": frame.data_url,
            "context": self.last_context,
            "foreground": foreground_info,
            "sentToModel": True,
            "changed": bool(change_debug.get("changed")) if change_debug else True,
            "diffScore": change_debug.get("diffScore") if change_debug else None,
        }


class PhoneTouchListener:
    def __init__(self, state: BridgeState) -> None:
        self.state = state
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.proc: subprocess.Popen[str] | None = None
        self.device: TouchDevice | None = None
        self.last_error = ""

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run_forever, name="phone-touch-listener", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def status(self) -> dict[str, Any]:
        return {
            "enabled": TOUCH_LISTENER_ENABLED,
            "autoAnalyze": TOUCH_AUTO_ANALYZE,
            "running": bool(self.thread and self.thread.is_alive()),
            "device": {
                "path": self.device.path,
                "name": self.device.name,
                "xRange": [self.device.x_min, self.device.x_max],
                "yRange": [self.device.y_min, self.device.y_max],
            } if self.device else None,
            "lastError": self.last_error,
        }

    def _run_forever(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.device = self._detect_device()
                self.last_error = ""
                self._run_getevent(self.device)
            except Exception as exc:
                self.last_error = str(exc)
            if not self.stop_event.is_set():
                time.sleep(1.0)

    def _detect_device(self) -> TouchDevice:
        out = adb_shell("getevent", "-lp", timeout=8)
        best: tuple[int, TouchDevice] | None = None
        for block in re.split(r"(?=add device\s+\d+:)", out):
            path_match = re.search(r"add device\s+\d+:\s+(\S+)", block)
            name_match = re.search(r'name:\s+"([^"]+)"', block)
            if not path_match or not name_match:
                continue
            if "ABS_MT_POSITION_X" not in block or "ABS_MT_POSITION_Y" not in block:
                continue
            x_match = re.search(r"ABS_MT_POSITION_X\s*:\s*value\s*-?\d+,\s*min\s*(-?\d+),\s*max\s*(-?\d+)", block)
            y_match = re.search(r"ABS_MT_POSITION_Y\s*:\s*value\s*-?\d+,\s*min\s*(-?\d+),\s*max\s*(-?\d+)", block)
            if not x_match or not y_match:
                continue
            name = name_match.group(1)
            score = 0
            if "INPUT_PROP_DIRECT" in block:
                score += 5
            if "ABS_MT_TRACKING_ID" in block:
                score += 4
            if "BTN_TOUCH" in block:
                score += 2
            lowered = name.lower()
            if "fp" in lowered or "fingerprint" in lowered:
                score -= 20
            if "pen" in lowered or "stylus" in lowered:
                score -= 10
            if lowered in {"vivo_ts", "touchscreen"}:
                score += 5
            device = TouchDevice(
                path=path_match.group(1),
                name=name,
                x_min=int(x_match.group(1)),
                x_max=int(x_match.group(2)),
                y_min=int(y_match.group(1)),
                y_max=int(y_match.group(2)),
            )
            if not best or score > best[0]:
                best = (score, device)
        if not best:
            raise RuntimeError("No direct touch input device found via adb getevent -lp")
        return best[1]

    def _adb_popen(self, *args: str) -> subprocess.Popen[str]:
        cmd = [ADB]
        if ADB_SERIAL:
            cmd.extend(["-s", ADB_SERIAL])
        cmd.extend(args)
        return subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)

    def _norm_point(self, raw_x: int, raw_y: int) -> Point:
        assert self.device is not None
        x_span = max(1, self.device.x_max - self.device.x_min)
        y_span = max(1, self.device.y_max - self.device.y_min)
        x = (raw_x - self.device.x_min) / x_span
        y = (raw_y - self.device.y_min) / y_span
        return Point(x=max(0.0, min(1.0, x)), y=max(0.0, min(1.0, y)))

    def _run_getevent(self, device: TouchDevice) -> None:
        self.proc = self._adb_popen("shell", "getevent", "-lt", device.path)
        assert self.proc.stdout is not None
        slots: dict[int, dict[str, Any]] = {0: {"active": False, "x": None, "y": None}}
        current_slot = 0
        primary_slot: int | None = None
        start_point: Point | None = None
        start_frame: Frame | None = None
        start_foreground: dict[str, Any] | None = None
        start_context: dict[str, Any] | None = None
        start_context_language: str | None = None
        last_point: Point | None = None
        started_at_ms = 0.0
        started_read_at_ms = 0.0
        last_move_at_ms = 0.0
        start_timestamp_source = "server-monotonic-now-ms"
        saw_up = False

        def is_significant_move(prev: Point | None, point: Point) -> bool:
            if prev is None:
                return True
            dx = (point.x - prev.x) * self.state.device_width
            dy = (point.y - prev.y) * self.state.device_height
            return (dx * dx + dy * dy) ** 0.5 >= max(2.0, TOUCH_MOVE_THRESHOLD_PX * 0.08)

        def active_points() -> list[tuple[int, Point]]:
            points: list[tuple[int, Point]] = []
            for slot, data in slots.items():
                if data.get("active") and data.get("x") is not None and data.get("y") is not None:
                    points.append((slot, self._norm_point(int(data["x"]), int(data["y"]))))
            return points

        while not self.stop_event.is_set():
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            event_read_at_ms = now_ms()
            event_device_ts_ms = self._line_device_ts_ms(line)
            event_time_ms = event_device_ts_ms if event_device_ts_ms is not None else event_read_at_ms
            event_timestamp_source = "android-getevent-device-ms" if event_device_ts_ms is not None else "server-monotonic-now-ms"
            if "ABS_MT_SLOT" in line:
                value = self._parse_event_value(line)
                if value is not None:
                    current_slot = max(0, value)
                    slots.setdefault(current_slot, {"active": False, "x": None, "y": None})
            elif "ABS_MT_TRACKING_ID" in line:
                value = self._parse_event_value(line)
                slots.setdefault(current_slot, {"active": False, "x": None, "y": None})
                if value is None or value < 0:
                    slots[current_slot]["active"] = False
                    saw_up = True
                else:
                    slots[current_slot]["active"] = True
                    if primary_slot is None:
                        primary_slot = current_slot
            elif "ABS_MT_POSITION_X" in line:
                value = self._parse_event_value(line)
                if value is not None:
                    slots.setdefault(current_slot, {"active": False, "x": None, "y": None})
                    slots[current_slot]["x"] = value
            elif "ABS_MT_POSITION_Y" in line:
                value = self._parse_event_value(line)
                if value is not None:
                    slots.setdefault(current_slot, {"active": False, "x": None, "y": None})
                    slots[current_slot]["y"] = value
            elif "BTN_TOUCH" in line and "UP" in line:
                for data in slots.values():
                    data["active"] = False
                saw_up = True
            elif "BTN_TOUCH" in line and "DOWN" in line:
                slots.setdefault(current_slot, {"active": True, "x": None, "y": None})
                slots[current_slot]["active"] = True
            elif "SYN_REPORT" in line:
                points = active_points()
                if start_point is None and points:
                    primary_slot, start_point = points[0]
                    last_point = start_point
                    started_at_ms = event_time_ms
                    started_read_at_ms = event_read_at_ms
                    last_move_at_ms = event_time_ms
                    start_timestamp_source = event_timestamp_source
                    self.state.mark_type_session_external_touch(start_point, started_read_at_ms)
                    start_frame = self.state.frames.before(started_read_at_ms) or self.state.frames.latest()
                    start_foreground = self.state.foreground_app(force=True)
                    start_context = self.state.prompt_context(start_foreground)
                    start_context_language = self.state.output_language
                elif start_point is not None:
                    point_by_slot = {slot: point for slot, point in points}
                    previous_point = last_point
                    if primary_slot in point_by_slot:
                        last_point = point_by_slot[primary_slot]
                    elif points:
                        primary_slot, last_point = points[0]
                    if last_point and is_significant_move(previous_point, last_point):
                        last_move_at_ms = event_time_ms
                    if not points or saw_up:
                        end_point = last_point or start_point
                        if end_point:
                            end_hold_ms = max(0, int(round(event_time_ms - (last_move_at_ms or started_at_ms))))
                            self.state.add_phone_touch_action(
                                start_point,
                                end_point,
                                started_at_ms,
                                event_time_ms,
                                start_frame=start_frame,
                                timestamp_source=start_timestamp_source,
                                started_read_at_ms=started_read_at_ms,
                                ended_read_at_ms=event_read_at_ms,
                                end_hold_ms=end_hold_ms,
                                start_foreground=start_foreground,
                                start_context=start_context,
                                start_context_language=start_context_language,
                            )
                        primary_slot = None
                        start_point = None
                        start_frame = None
                        start_foreground = None
                        start_context = None
                        start_context_language = None
                        last_point = None
                        started_at_ms = 0.0
                        started_read_at_ms = 0.0
                        last_move_at_ms = 0.0
                        start_timestamp_source = "server-monotonic-now-ms"
                saw_up = False

    def _line_device_ts_ms(self, line: str) -> float | None:
        match = re.match(r"^\[\s*([0-9]+(?:\.[0-9]+)?)\]", line)
        if not match:
            return None
        try:
            return float(match.group(1)) * 1000.0
        except ValueError:
            return None

    def _parse_event_value(self, line: str) -> int | None:
        raw = line.rsplit(None, 1)[-1].strip()
        lowered = raw.lower()
        if lowered == "down":
            return 1
        if lowered == "up":
            return 0
        try:
            value = int(raw, 16)
            if value == 0xFFFFFFFF:
                return -1
            return value
        except ValueError:
            return None


state = BridgeState()
app = FastAPI(title="KnowUScreen Real Phone Bridge")


@app.on_event("startup")
def on_startup() -> None:
    try:
        state.refresh_device_size()
    except Exception as exc:
        state.frames.set_error(str(exc))
    state.reader.start()
    state.start_touch_services()


@app.on_event("shutdown")
def on_shutdown() -> None:
    state.reader.stop()
    state.stop_touch_services()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    if state.device_width <= 0 or state.device_height <= 0:
        try:
            state.refresh_device_size()
        except Exception:
            pass
    latest = state.frames.latest()
    frame_status = state.frames.status()
    reader_status = state.reader.status()
    foreground = state.foreground_app()
    touch_status = state.touch_listener.status() if state.touch_listener else {
        "enabled": TOUCH_LISTENER_ENABLED,
        "autoAnalyze": TOUCH_AUTO_ANALYZE,
        "running": False,
        "device": None,
        "lastError": "",
    }
    capture_live = bool(reader_status.get("source_alive") and reader_status.get("ffmpeg_alive"))
    frame_fresh = bool(frame_status.get("latest_age_ms") is not None and frame_status["latest_age_ms"] <= 1500)
    touch_live = bool(touch_status.get("running") and not touch_status.get("lastError"))
    if latest and capture_live and frame_fresh and touch_live:
        service_status = "ok"
    elif latest:
        service_status = "degraded"
    else:
        service_status = "starting"
    frame_status.update({
        "captureLive": capture_live,
        "fresh": frame_fresh,
        "stale": not frame_fresh,
    })
    return {
        "status": service_status,
        "prompt_version": PROMPT_VERSION,
        "output_language": state.output_language,
        "device": {"width": state.device_width, "height": state.device_height},
        "frame": frame_status,
        "context": state.last_context,
        "foreground": foreground,
        "keyboard": state.ime_status(),
        "touch": {
            **touch_status,
            "actions": len(state.touch_actions),
            "latest": state.recent_touch_actions(1)[0] if state.recent_touch_actions(1) else None,
        },
        "tell_generate_url": TELL_GENERATE_URL,
        "change_detection": {
            "diff_threshold": DIFF_THRESHOLD,
            "effective_diff_threshold": max(DIFF_THRESHOLD, DIFF_NOISE_FLOOR),
            "diff_noise_floor": DIFF_NOISE_FLOOR,
            "diff_score_precision": 6,
            "diff_method": "max-global-local-weighted",
            "local_weight": DIFF_LOCAL_WEIGHT,
            "local_width_ratio": DIFF_LOCAL_WIDTH_RATIO,
            "local_height_ratio": DIFF_LOCAL_HEIGHT_RATIO,
            "local_center": "touch-start",
        },
        "package_app_map": {
            "path": str(PACKAGE_APP_MAP_PATH),
            "entries": len(state.package_app_map),
        },
        "scrcpy": {
            "capture_backend": CAPTURE_BACKEND,
            "max_size": SCRCPY_MAX_SIZE,
            "max_fps": SCRCPY_MAX_FPS,
            "frame_fps": FRAME_FPS,
            "bit_rate": SCRCPY_BIT_RATE,
            "video_codec_options": SCRCPY_VIDEO_CODEC_OPTIONS,
            "reader": state.reader.status(),
        },
    }


@app.get("/api/frame/latest")
def latest_frame_json() -> dict[str, Any]:
    frame = state.frames.latest()
    if not frame:
        raise HTTPException(status_code=503, detail="No frame yet")
    return {
        "id": frame.id,
        "capturedAtMs": frame.captured_at_ms,
        "width": frame.width,
        "height": frame.height,
        "image": frame.data_url,
    }


@app.get("/frame.jpg")
def latest_frame_jpeg() -> Any:
    frame = state.frames.latest()
    if not frame:
        raise HTTPException(status_code=503, detail="No frame yet")
    return Response(frame.data, media_type="image/jpeg")


@app.get("/stream.mjpg")
def mjpeg_stream(request: Request) -> StreamingResponse:
    async def generate() -> Any:
        last_data: bytes | None = None
        last_sent = 0.0
        while not await request.is_disconnected():
            frame = state.frames.latest()
            clock = time.monotonic()
            # Reuse encoded capture frames, sending only the newest frame to
            # slow viewers. Static screens need only an occasional keepalive.
            if frame and (frame.data != last_data or clock - last_sent >= 2.0):
                last_data = frame.data
                last_sent = clock
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame.data)}\r\n".encode("ascii")
                    + f"X-Frame-Id: {frame.id}\r\n".encode("ascii")
                    + f"X-Captured-At-Ms: {frame.captured_at_ms:.3f}\r\n\r\n".encode("ascii")
                    + frame.data
                    + b"\r\n"
                )
            await asyncio.sleep(1.0 / 12.0)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/explain_latest")
def explain_latest(req: ExplainLatestRequest) -> JSONResponse:
    with state.inference_lock:
        return _explain_latest(req)


def _explain_latest(req: ExplainLatestRequest) -> JSONResponse:
    frame = state.frames.latest()
    if not frame:
        raise HTTPException(status_code=503, detail="No frame yet")
    foreground = state.foreground_app(force=True)
    question = req.question if "question" in req.model_fields_set else None
    prompt_payload = state.build_prompt_payload(None, question, foreground=foreground)
    prompt = state.build_prompt_text(prompt_payload)
    debug = {
        "foreground": foreground,
        "promptVersion": PROMPT_VERSION,
        "latestFrame": {
            "id": frame.id,
            "capturedAtMs": frame.captured_at_ms,
            "ageMs": round(now_ms() - frame.captured_at_ms, 1),
            "size": f"{frame.width}x{frame.height}",
        }
    }
    try:
        result = state.call_vlm(frame, prompt, debug, model_input=prompt_payload)
        debug["actionUiBbox"] = None
        debug["modelRawResponse"] = result["raw"]
        response = state.normalize_gui_response(result["raw"], force_no_action=True)
        state.last_context = state.response_context(response, foreground)
        history = state.add_model_history(
            source="screen-description",
            model_input=prompt_payload,
            model_input_image=frame.data_url,
            prompt=prompt,
            response=response,
            debug=debug,
            foreground=foreground,
        )
        return JSONResponse({
            "ok": True,
            "historyId": history["id"],
            "modelInput": prompt_payload,
            "modelInputImage": frame.data_url,
            "prompt": prompt,
            "debug": debug,
            "response": response,
            "modelRawResponse": result["raw"],
            "image": frame.data_url,
            "context": state.last_context,
            "foreground": foreground,
        })
    except Exception as exc:
        return JSONResponse({"ok": False, "prompt": prompt, "debug": debug, "error": str(exc)}, status_code=500)


@app.post("/api/settings")
def update_settings(req: OutputLanguageRequest) -> dict[str, Any]:
    changed = state.set_output_language(req.output_language)
    return {"ok": True, "output_language": state.output_language, "context_reset": changed}


@app.get("/api/context")
def context() -> dict[str, Any]:
    foreground = state.foreground_app()
    return {
        "context": state.last_context,
        "frame": state.frames.status(),
        "device": {"width": state.device_width, "height": state.device_height},
        "foreground": foreground,
        "keyboard": state.ime_status(),
    }


@app.get("/api/touch/actions")
def touch_actions(limit: int = 20) -> dict[str, Any]:
    safe_limit = max(1, min(80, int(limit)))
    return {
        "actions": state.recent_touch_actions(safe_limit),
        "keyboard": state.ime_status(),
        "touch": state.touch_listener.status() if state.touch_listener else {
            "enabled": TOUCH_LISTENER_ENABLED,
            "autoAnalyze": TOUCH_AUTO_ANALYZE,
            "running": False,
            "device": None,
            "lastError": "",
        },
    }


@app.get("/api/model/history")
def model_history(limit: int = 30, include_images: bool = False) -> dict[str, Any]:
    safe_limit = max(1, min(60, int(limit)))
    return {"history": state.recent_model_history(safe_limit, include_images=include_images)}


@app.get("/api/model/history/{history_id}")
def model_history_item(history_id: int) -> dict[str, Any]:
    record = state.model_history_record(history_id)
    if not record:
        raise HTTPException(status_code=404, detail="history record not found")
    return {"record": record}


@app.post("/api/model/clear")
def clear_model_cache() -> dict[str, Any]:
    return {"ok": True, **state.clear_model_cache()}
