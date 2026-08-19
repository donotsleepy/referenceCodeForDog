#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2 VLM pipeline:

1. Connect MagicDog TTS through the SDK.
2. Capture camera frames from RTSP by default.
3. Capture a frame for each inspection point.
4. Send the image or cropped ROI to local Ollama or cloud Qwen-VL.
5. Parse the returned value, save evidence, and play TTS.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import os
import queue
import re
import select
import signal
import sys
import threading
import time
import termios
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib import error, request
import tty

import cv2
import numpy as np


SDK_ROOT = Path(__file__).resolve().parents[2]
for candidate in (SDK_ROOT / "lib" / "x86_64", SDK_ROOT / "build"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))

try:
    import magicdog_python as magicdog
except ImportError as exc:
    magicdog = None
    _MAGICDOG_IMPORT_ERROR = exc
else:
    _MAGICDOG_IMPORT_ERROR = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def ok(status) -> bool:
    if magicdog is None:
        return False
    return status.code == magicdog.ErrorCode.OK


def parse_roi(text: str) -> Optional[Tuple[int, int, int, int]]:
    text = text.strip()
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be x,y,w,h")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError("ROI width and height must be positive")
    return x, y, w, h


def clamp_roi(roi: Tuple[int, int, int, int], frame: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x, y, rw, rh = roi
    x = max(0, min(int(x), w - 1))
    y = max(0, min(int(y), h - 1))
    rw = max(1, min(int(rw), w - x))
    rh = max(1, min(int(rh), h - y))
    return x, y, rw, rh


def crop_roi(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    if roi is None:
        return frame.copy(), None
    x, y, w, h = clamp_roi(roi, frame)
    return frame[y : y + h, x : x + w].copy(), (x, y, w, h)


def image_msg_to_bgr(img) -> np.ndarray:
    height = int(img.height)
    width = int(img.width)
    encoding = str(img.encoding).lower()
    data = np.frombuffer(bytes(img.data), dtype=np.uint8)

    if encoding in ("bgr8", "rgb8"):
        step = int(img.step) if int(img.step) > 0 else width * 3
        frame = data.reshape((height, step))[:, : width * 3].reshape((height, width, 3))
        if encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return frame

    if encoding in ("mono8", "8uc1"):
        step = int(img.step) if int(img.step) > 0 else width
        gray = data.reshape((height, step))[:, :width]
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Some SDK builds may pass compressed camera payloads.
    decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if decoded is not None:
        return decoded
    raise ValueError(f"unsupported image encoding: {img.encoding}")


class LatestFrame:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._stamp = 0.0

    def update(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame.copy()
            self._stamp = time.time()

    def get(self) -> tuple[Optional[np.ndarray], float]:
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._stamp


class RtspFrameSource:
    def __init__(self, url: str) -> None:
        self.url = url
        self.cap = None

    def open(self) -> np.ndarray:
        errors = []
        for label, url, options in self._open_candidates():
            old_options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            if options:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
            elif "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
                del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]
            try:
                logging.info("trying RTSP candidate: %s url=%s options=%s", label, url, options or "-")
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    errors.append(f"{label}: open failed")
                    cap.release()
                    continue
                self.cap = cap
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                frame = self.read(timeout_s=5.0)
                if frame is not None:
                    self.url = url
                    logging.info("RTSP opened with %s", label)
                    return frame
                errors.append(f"{label}: opened but no frame")
                self.close()
            finally:
                if old_options is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_options
        raise RuntimeError(f"cannot open RTSP stream. Tried {len(errors)} candidates: {'; '.join(errors)}")

    def _open_candidates(self) -> list[tuple[str, str, str]]:
        urls = [self.url]
        if self.url.startswith("rtsp://") and self.url.rstrip("/").count("/") == 2:
            base = self.url.rstrip("/")
            urls.extend([f"{base}/stream", f"{base}/live", f"{base}/video"])
        seen = []
        unique_urls = []
        for url in urls:
            if url not in seen:
                seen.append(url)
                unique_urls.append(url)
        transports = [
            ("tcp", "rtsp_transport;tcp"),
            ("udp", "rtsp_transport;udp"),
            ("default", ""),
        ]
        return [(f"{transport}:{url}", url, options) for url in unique_urls for transport, options in transports]

    def read(self, timeout_s: float = 3.0) -> Optional[np.ndarray]:
        if self.cap is None:
            raise RuntimeError("RTSP source is not open")
        deadline = time.time() + timeout_s
        last = None
        while time.time() < deadline:
            ok_read, frame = self.cap.read()
            if ok_read and frame is not None:
                last = frame
                # Drain a few frames so Enter captures a fresh image.
                for _ in range(2):
                    ok_more, more = self.cap.read()
                    if ok_more and more is not None:
                        last = more
                return last
            time.sleep(0.05)
        return last

    def close(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


class TerminalKeyListener:
    def __init__(self) -> None:
        self.events: "queue.Queue[str]" = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._fd = None
        self._old_settings = None
        self.enabled = False

    def start(self) -> None:
        if not sys.stdin.isatty():
            logging.warning("stdin is not a TTY; terminal Enter/ESC controls disabled")
            return
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self.enabled = True
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            readable, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not readable:
                continue
            ch = sys.stdin.read(1)
            if ch in ("\n", "\r"):
                self.events.put("capture")
            elif ch == "\x1b":
                self.events.put("quit")

    def get_nowait(self) -> Optional[str]:
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.enabled and self._fd is not None and self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
        self.enabled = False


@dataclass
class VlmReading:
    value: str
    confidence: float = 0.0
    label: str = ""


@dataclass
class LeakResult:
    status: str = "uncertain"
    confidence: float = 0.0
    evidence: str = ""


@dataclass
class VlmResult:
    value: str
    confidence: float
    raw_response: str
    readings: List[VlmReading] = field(default_factory=list)
    leakage: LeakResult = field(default_factory=LeakResult)


VLM_PROMPT = (
    "You are an industrial inspection vision system. Analyze one image and complete two tasks: "
    "Task A: read all clearly visible temperature meters, thermometers, electronic displays, "
    "instrument panels, or seven-segment numeric displays. "
    "Task B: detect the simulated chemical leakage target used in the competition. "
    "The leakage target is a clearly visible colored liquid/leakage region, usually red or green, "
    "placed on the ground or shown as a printed target image on/near a box. "
    "Return exactly one compact JSON object with two top-level keys: readings and leakage. "
    "readings must be a list. Each item must contain value and confidence. "
    "Each value must copy the actual visible main reading only, using digits, decimal point, plus sign, or minus sign. "
    "Pay special attention to a + or - sign immediately before the digits. Include the sign only when it is visible. "
    "Carefully check for a small decimal point between digits. If a decimal point is visible, include it. "
    "Ignore unit marks such as C, F, ℃, °C, degree, percent, or any small text below or beside the main reading. "
    "Do not convert unit marks or symbols into digits. Do not include units. "
    "Do not guess from labels or surrounding text. "
    "When multiple meters are visible, return all clear readings from left to right, then top to bottom. "
    "If no clear reading is visible, return an empty readings list. "
    "leakage must be an object with status, confidence, and evidence. "
    "status must be exactly one of: leaking, not_leaking, uncertain. "
    "Use leaking when a red, green, or otherwise clearly colored simulated liquid/leakage area is visible. "
    "The colored region may look like a puddle, spill, stain, irregular patch, or printed leakage image. "
    "Do not require a real container, pipe, valve, flowing liquid, glossy wet surface, or physical damage. "
    "Use not_leaking when the inspection target area is visible and there is no colored simulated leakage region. "
    "Use uncertain when the target area is occluded, too blurry, too dark, or no leakage inspection target is visible. "
    "evidence must be a short English phrase describing the visual evidence. "
    "Do not return markdown or explanations."
)


class BaseVlmClient:
    def __init__(
        self,
        model: str,
        timeout_s: float,
        max_side: int = 1600,
        min_side: int = 0,
        force_one_decimal: bool = False,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.max_side = max(256, int(max_side))
        self.min_side = max(0, int(min_side))
        self.force_one_decimal = force_one_decimal

    def prepare_image_for_vlm(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        side = max(h, w)
        out = image_bgr
        if self.min_side and side < self.min_side:
            scale = self.min_side / float(side)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            out = cv2.resize(out, new_size, interpolation=cv2.INTER_CUBIC)
        h, w = out.shape[:2]
        side = max(h, w)
        if side > self.max_side:
            scale = self.max_side / float(side)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            out = cv2.resize(out, new_size, interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(out, (0, 0), 1.0)
        return cv2.addWeighted(out, 1.35, blurred, -0.35, 0)

    def encode_jpeg_base64(self, image_bgr: np.ndarray) -> str:
        ok_encode, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok_encode:
            raise ValueError("failed to encode image as jpg")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    @staticmethod
    def parse_jsonish(text: str):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
            match = re.search(r"\[[^\]]*\]", text, flags=re.S)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return {}

    def result_from_response(self, text: str) -> VlmResult:
        parsed = self.parse_jsonish(text.strip())
        readings = extract_readings(parsed, text, self.force_one_decimal)
        leakage = extract_leakage(parsed)
        if not readings:
            return VlmResult(value="?", confidence=0.0, raw_response=text, readings=[], leakage=leakage)
        value = ",".join(reading.value for reading in readings)
        confidence = sum(reading.confidence for reading in readings) / float(len(readings))
        confidence = max(0.0, min(1.0, confidence))
        return VlmResult(value=value, confidence=confidence, raw_response=text, readings=readings, leakage=leakage)


class OllamaVlmClient(BaseVlmClient):
    def __init__(
        self,
        url: str,
        model: str,
        timeout_s: float,
        max_side: int = 960,
        min_side: int = 900,
        force_one_decimal: bool = False,
    ) -> None:
        super().__init__(model, timeout_s, max_side, min_side, force_one_decimal)
        self.url = url

    def recognize_meter(self, image_bgr: np.ndarray) -> VlmResult:
        payload = {
            "model": self.model,
            "prompt": VLM_PROMPT,
            "images": [self.encode_jpeg_base64(image_bgr)],
            "stream": False,
            "options": {"temperature": 0},
        }
        req = request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama API request failed: HTTP {exc.code}: {detail[:500]}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Ollama API request failed: {exc}") from exc

        outer = json.loads(body)
        text = str(outer.get("response", "")).strip()
        return self.result_from_response(text)


class QwenCloudVlmClient(BaseVlmClient):
    def __init__(
        self,
        url: str,
        api_key: str,
        model: str,
        timeout_s: float,
        max_side: int = 1600,
        min_side: int = 0,
        force_one_decimal: bool = False,
        no_proxy: bool = False,
    ) -> None:
        super().__init__(model, timeout_s, max_side, min_side, force_one_decimal)
        self.url = url
        self.api_key = api_key
        self.opener = request.build_opener(request.ProxyHandler({})) if no_proxy else request.build_opener()

    def recognize_meter(self, image_bgr: np.ndarray) -> VlmResult:
        image_url = "data:image/jpeg;base64," + self.encode_jpeg_base64(image_bgr)
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": VLM_PROMPT},
                    ],
                }
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        req = request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qwen cloud API request failed: HTTP {exc.code}: {detail[:800]}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Qwen cloud API request failed: {exc}") from exc

        outer = json.loads(body)
        try:
            message = outer["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Qwen cloud API returned unexpected response: {body[:800]}") from exc
        if isinstance(message, list):
            text = "".join(str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in message)
        else:
            text = str(message)
        return self.result_from_response(text.strip())


def normalize_value(value_obj, raw_text: str = "") -> str:
    def clean(text: str) -> str:
        text = str(text if text is not None else "").strip()
        text = text.replace("＋", "+").replace("﹢", "+")
        text = text.replace("－", "-").replace("−", "-").replace("﹣", "-").replace("–", "-")
        text = re.sub(r"(负|minus|negative)\s*(\d)", r"-\2", text, flags=re.I)
        text = re.sub(r"(正|plus|positive)\s*(\d)", r"+\2", text, flags=re.I)
        return text.replace("℃", "").replace("°C", "").replace("摄氏度", "").replace("度", "").strip()

    number_pattern = r"[+-]?\d+(?:\.\d+)?"
    value = clean(value_obj)
    if value and value not in {"?", "None", "null", "未知", "无法确定"}:
        match = re.search(number_pattern, value)
        if match:
            return match.group(0)
    match = re.search(number_pattern, clean(raw_text))
    if match:
        return match.group(0)
    return "?"


def parse_confidence(value_obj: Any) -> float:
    try:
        confidence = float(value_obj if value_obj is not None else 0)
    except (TypeError, ValueError):
        confidence = 0.0
    return max(0.0, min(1.0, confidence))


def normalize_leak_status(value_obj: Any) -> str:
    text = str(value_obj if value_obj is not None else "").strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    if text in {"leaking", "leak", "leakage", "true", "yes", "detected"}:
        return "leaking"
    if text in {"not_leaking", "no_leak", "no_leakage", "false", "no", "normal", "none"}:
        return "not_leaking"
    return "uncertain"


def extract_leakage(parsed: Any) -> LeakResult:
    if not isinstance(parsed, dict):
        return LeakResult()
    leak_obj = parsed.get("leakage", parsed.get("leak", parsed.get("oil_leakage", {})))
    if isinstance(leak_obj, dict):
        status = normalize_leak_status(leak_obj.get("status", leak_obj.get("leaking", "uncertain")))
        confidence = parse_confidence(leak_obj.get("confidence", 0))
        evidence = str(leak_obj.get("evidence", leak_obj.get("description", "")) or "").strip()
        return LeakResult(status=status, confidence=confidence, evidence=evidence)
    if leak_obj not in ({}, None, ""):
        return LeakResult(status=normalize_leak_status(leak_obj), confidence=0.0, evidence="")
    return LeakResult()


def extract_readings(parsed: Any, raw_text: str, force_one_decimal: bool = False) -> List[VlmReading]:
    candidates: List[Any] = []
    if isinstance(parsed, dict):
        for key in ("readings", "meters", "results", "values"):
            value = parsed.get(key)
            if isinstance(value, list):
                candidates.extend(value)
                break
        if not candidates and "value" in parsed:
            candidates.append(parsed)
    elif isinstance(parsed, list):
        candidates.extend(parsed)

    readings: List[VlmReading] = []
    for index, item in enumerate(candidates, start=1):
        if isinstance(item, dict):
            value = normalize_value(item.get("value", item.get("reading", item.get("temperature", "?"))))
            confidence = parse_confidence(item.get("confidence", 0))
            label = str(item.get("label", item.get("name", f"meter_{index}")) or "")
        else:
            value = normalize_value(item)
            confidence = 0.0
            label = f"meter_{index}"
        if force_one_decimal:
            value = force_one_decimal_value(value)
        if value and value != "?":
            readings.append(VlmReading(value=value, confidence=confidence, label=label))

    if readings:
        return readings

    cleaned = raw_text.strip()
    if not cleaned:
        return []
    matches = re.findall(r"[+-]?\d+(?:\.\d+)?", cleaned)
    seen = set()
    for match in matches:
        value = force_one_decimal_value(match) if force_one_decimal else match
        if value in seen:
            continue
        seen.add(value)
        readings.append(VlmReading(value=value, confidence=0.0, label=f"meter_{len(readings) + 1}"))
    return readings[:8]


def force_one_decimal_value(value: str) -> str:
    if not value or value == "?":
        return value
    decimal_match = re.fullmatch(r"([+-]?\d+)\.(\d+)", value)
    if decimal_match:
        integer_part, decimal_part = decimal_match.groups()
        return f"{integer_part}.{decimal_part[0]}"
    match = re.fullmatch(r"([+-]?)(\d{2,})", value)
    if not match:
        return value
    sign, digits = match.groups()
    return f"{sign}{digits[:-1]}.{digits[-1]}"


def speech_text_for_result(template: str, point: int, result: VlmResult) -> str:
    parts = []
    if not result.readings:
        parts.append(f"第{point}次识别，未识别到温度")
    elif len(result.readings) > 1:
        values = "，".join(f"{reading.value}度" for reading in result.readings)
        parts.append(f"第{point}次识别到{len(result.readings)}个温度，分别为{values}")
    else:
        parts.append(template.format(point=point, value=result.value, confidence=f"{result.confidence:.2f}"))

    if result.leakage.status == "leaking":
        parts.append("存在泄漏")
    elif result.leakage.status == "not_leaking":
        parts.append("未检测到泄漏")
    else:
        parts.append("泄漏情况不确定")
    return "，".join(parts)


def speak(audio, text: str, request_id: str) -> bool:
    if audio is None:
        logging.warning("TTS skipped because audio controller is unavailable: %s", text)
        return False
    cmd = magicdog.TtsCommand()
    cmd.id = request_id
    cmd.content = text
    cmd.priority = magicdog.TtsPriority.HIGH
    cmd.mode = magicdog.TtsMode.CLEARTOP
    status = audio.play(cmd)
    if not ok(status):
        logging.error("TTS failed: code=%s message=%s", status.code, status.message)
        return False
    logging.info("TTS sent: %s", text)
    return True


def sdk_features_for_tts():
    try:
        return magicdog.SdkFeature.HIGH_LEVEL_MOTION | magicdog.SdkFeature.SLAM_NAVIGATION
    except TypeError:
        combined = int(magicdog.SdkFeature.HIGH_LEVEL_MOTION) | int(magicdog.SdkFeature.SLAM_NAVIGATION)
        try:
            return magicdog.SdkFeature(combined)
        except (TypeError, ValueError):
            return magicdog.SdkFeature.ALL


def connect_tts_robot(local_ip: str, robot_ip: str):
    robot = magicdog.MagicRobot()
    logging.info("initializing gRPC SDK for TTS: local_ip=%s robot_ip=%s", local_ip, robot_ip)
    if not robot.initialize_grpc_only(local_ip, sdk_features_for_tts(), robot_ip):
        raise RuntimeError("initialize_grpc_only failed")
    status = robot.connect()
    if not ok(status):
        robot.shutdown()
        raise RuntimeError(f"connect robot failed: code={status.code} message={status.message}")
    audio = robot.get_audio_controller()
    try:
        audio.initialize()
    except Exception as exc:
        logging.warning("audio.initialize warning: %s", exc)
    return robot, audio


def annotate(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]], value: str, confidence: float) -> np.ndarray:
    out = frame.copy()
    if roi:
        x, y, w, h = roi
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 255), 2)
    cv2.putText(
        out,
        f"value={value} conf={confidence:.2f}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def wait_for_frame(latest: LatestFrame, timeout_s: float) -> Optional[np.ndarray]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        frame, _ = latest.get()
        if frame is not None:
            return frame
        time.sleep(0.1)
    return None


def process_capture(
    point: int,
    frame: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    capture_dir: Path,
    writer: csv.writer,
    csv_file,
    vlm: BaseVlmClient,
    audio,
    no_tts: bool,
    speech_template: str,
) -> VlmResult:
    crop, used_roi = crop_roi(frame, roi)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = capture_dir / f"point_{point}_{ts}_raw.jpg"
    crop_path = capture_dir / f"point_{point}_{ts}_crop.jpg"
    result_path = capture_dir / f"point_{point}_{ts}_result.jpg"
    response_path = capture_dir / f"point_{point}_{ts}_model_response.txt"

    model_input = vlm.prepare_image_for_vlm(crop)
    cv2.imwrite(str(raw_path), frame)
    cv2.imwrite(str(crop_path), model_input)
    logging.info("point %d: sending image to %s", point, vlm.model)

    try:
        result = vlm.recognize_meter(model_input)
    except Exception as exc:
        logging.exception("point %d VLM recognition failed", point)
        result = VlmResult(value="?", confidence=0.0, raw_response=str(exc))

    response_path.write_text(result.raw_response, encoding="utf-8")
    result_img = annotate(frame, used_roi, result.value, result.confidence)
    cv2.imwrite(str(result_path), result_img)

    logging.info("point %d recognized: value=%s confidence=%.2f", point, result.value, result.confidence)
    logging.info(
        "point %d leakage: status=%s confidence=%.2f evidence=%s",
        point,
        result.leakage.status,
        result.leakage.confidence,
        result.leakage.evidence,
    )
    logging.info("point %d model raw response: %s", point, result.raw_response[:300])
    if not no_tts:
        text = speech_text_for_result(speech_template, point, result)
        speak(audio, text, f"task2_vlm_{point}_{ts}")

    writer.writerow(
        [
            point,
            ts,
            result.value,
            f"{result.confidence:.3f}",
            "" if used_roi is None else ",".join(str(v) for v in used_roi),
            result.leakage.status,
            f"{result.leakage.confidence:.3f}",
            result.leakage.evidence,
            raw_path,
            crop_path,
            result_path,
            response_path,
        ]
    )
    csv_file.flush()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="MagicDog Task2 VLM capture, recognize, and TTS")
    parser.add_argument("--local-ip", default="192.168.55.10")
    parser.add_argument("--robot-ip", default="192.168.55.200")
    parser.add_argument("--camera-source", default="rtsp", choices=("rtsp", "sdk"))
    parser.add_argument("--rtsp-url", default="", help="default: rtsp://<robot-ip>:8082")
    parser.add_argument("--points", type=int, default=5)
    parser.add_argument("--roi", default="", help="optional crop ROI: x,y,w,h")
    parser.add_argument("--vlm-provider", default="ollama", choices=("ollama", "qwen-cloud"))
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate")
    parser.add_argument("--qwen-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
    parser.add_argument("--qwen-api-key", default=os.environ.get("DASHSCOPE_API_KEY", ""))
    parser.add_argument("--no-proxy", action="store_true", help="ignore HTTP proxy environment variables for qwen-cloud requests")
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--vlm-max-side", type=int, default=960, help="resize image sent to VLM so the longest side is at most this many pixels")
    parser.add_argument("--vlm-min-side", type=int, default=900, help="upscale image sent to VLM so the longest side is at least this many pixels")
    parser.add_argument("--force-one-decimal", action="store_true", help="if the model returns an integer, insert a decimal point before the last digit")
    parser.add_argument("--capture-dir", default=str(SDK_ROOT / "competition" / "task2" / "captures"))
    parser.add_argument("--log-csv", default=str(SDK_ROOT / "competition" / "task2" / "logs" / "task2_vlm_results.csv"))
    parser.add_argument("--auto", action="store_true", help="capture every --interval seconds instead of waiting for Enter")
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--batch", action="store_true", help="use old fixed-point terminal prompt flow instead of live preview")
    parser.add_argument("--speech-template", default="当前温度为{value}度", help="format fields: {point}, {value}, {confidence}")
    args = parser.parse_args()

    needs_sdk = (not args.no_tts) or args.camera_source == "sdk"
    if needs_sdk and magicdog is None:
        logging.error(
            "Cannot import magicdog_python. Run:\n"
            "  export PYTHONPATH=$HOME/magicdog_sdk-1.2.x/lib/x86_64:$PYTHONPATH\n"
            "  export LD_LIBRARY_PATH=$HOME/magicdog_sdk-1.2.x/lib/x86_64:$LD_LIBRARY_PATH\n"
            "  import error: %s",
            _MAGICDOG_IMPORT_ERROR,
        )
        return 1

    capture_dir = Path(args.capture_dir)
    log_csv = Path(args.log_csv)
    capture_dir.mkdir(parents=True, exist_ok=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    roi = parse_roi(args.roi)
    latest = LatestFrame()
    model = args.model
    max_side = args.vlm_max_side
    min_side = args.vlm_min_side
    if args.vlm_provider == "qwen-cloud":
        if not args.qwen_api_key:
            logging.error("qwen-cloud requires an API key. Run: export DASHSCOPE_API_KEY='your_api_key'")
            return 1
        if model == "qwen2.5vl:3b":
            model = "qwen-vl-max"
        if max_side == 960:
            max_side = 1600
        if min_side == 900:
            min_side = 0
        vlm: BaseVlmClient = QwenCloudVlmClient(
            args.qwen_url,
            args.qwen_api_key,
            model,
            args.timeout,
            max_side,
            min_side,
            args.force_one_decimal,
            args.no_proxy,
        )
    else:
        vlm = OllamaVlmClient(
            args.ollama_url,
            model,
            args.timeout,
            max_side,
            min_side,
            args.force_one_decimal,
        )
    logging.info("using VLM provider=%s model=%s max_side=%s min_side=%s", args.vlm_provider, vlm.model, vlm.max_side, vlm.min_side)
    if args.vlm_provider == "qwen-cloud":
        logging.info("qwen cloud url=%s no_proxy=%s", args.qwen_url, args.no_proxy)
    robot = None
    audio = None
    sensor = None
    rtsp = None

    def shutdown(signum=None, frame=None) -> None:
        logging.info("shutdown requested")
        try:
            if rtsp:
                rtsp.close()
            if sensor:
                try:
                    sensor.unsubscribe_rgbd_color_image()
                    sensor.close_rgbd_camera()
                except Exception:
                    pass
            if robot:
                robot.shutdown()
        finally:
            raise SystemExit(0)

    signal.signal(signal.SIGINT, shutdown)

    if args.camera_source == "rtsp":
        rtsp_url = args.rtsp_url.strip() or f"rtsp://{args.robot_ip}:8082"
        logging.info("opening RTSP camera: %s", rtsp_url)
        try:
            rtsp = RtspFrameSource(rtsp_url)
            first_frame = rtsp.open()
        except Exception as exc:
            logging.error("RTSP camera failed: %s", exc)
            if robot:
                robot.shutdown()
            return 1
        logging.info("RTSP camera ready: %sx%s", first_frame.shape[1], first_frame.shape[0])
        if not args.no_tts:
            try:
                robot, audio = connect_tts_robot(args.local_ip, args.robot_ip)
            except Exception as exc:
                logging.error("TTS SDK connection failed: %s", exc)
                rtsp.close()
                return 1
    else:
        logging.info("initializing full SDK camera source: local_ip=%s", args.local_ip)
        if robot is not None:
            try:
                robot.shutdown()
            except Exception:
                pass
        robot = magicdog.MagicRobot()
        if not robot.initialize(args.local_ip):
            logging.error("robot sdk initialize failed")
            robot.shutdown()
            return 1
        status = robot.connect()
        if not ok(status):
            logging.error("connect robot failed: code=%s message=%s", status.code, status.message)
            robot.shutdown()
            return 1
        sensor = robot.get_sensor_controller()
        if audio is None:
            audio = robot.get_audio_controller()
        status = robot.open_channel_switch()
        if not ok(status):
            logging.error("open channel failed: %s", status.message)
            robot.shutdown()
            return 1
        status = sensor.open_rgbd_camera()
        if not ok(status):
            logging.error("open rgbd camera failed: %s", status.message)
            robot.shutdown()
            return 1

        def image_callback(img) -> None:
            try:
                latest.update(image_msg_to_bgr(img))
            except Exception as exc:
                logging.warning("image conversion failed: %s", exc)

        sensor.subscribe_rgbd_color_image(image_callback)
        logging.info("waiting for RGBD color frames...")
        first_frame = wait_for_frame(latest, 10.0)
        if first_frame is None:
            logging.error("no camera frame received")
            robot.shutdown()
            return 1
        logging.info("SDK camera ready: %sx%s", first_frame.shape[1], first_frame.shape[0])

    exists = log_csv.exists()
    with log_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(
                [
                    "point",
                    "timestamp",
                    "value",
                    "confidence",
                    "roi",
                    "leak_status",
                    "leak_confidence",
                    "leak_evidence",
                    "raw_image",
                    "crop_image",
                    "result_image",
                    "model_response",
                ]
            )

        if args.camera_source == "rtsp" and not args.batch:
            window_name = "MagicDog Task2 Live - Enter capture, ESC quit"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            key_listener = TerminalKeyListener()
            key_listener.start()
            stop_requested = False
            busy = threading.Event()
            worker_thread: Optional[threading.Thread] = None
            current_frame = first_frame.copy()
            point = 1
            status_text = "Ready: press Enter to capture, ESC to quit"

            def capture_worker(capture_point: int, capture_frame: np.ndarray) -> None:
                nonlocal status_text
                busy.set()
                status_text = f"Recognizing point {capture_point}..."
                try:
                    result = process_capture(
                        capture_point,
                        capture_frame,
                        roi,
                        capture_dir,
                        writer,
                        f,
                        vlm,
                        audio,
                        args.no_tts,
                        args.speech_template,
                    )
                    status_text = f"Point {capture_point}: {result.value} ({result.confidence:.2f})"
                finally:
                    busy.clear()

            logging.info("live preview ready. Press Enter in terminal/window to capture; press ESC to quit.")
            try:
                while not stop_requested:
                    frame = rtsp.read(timeout_s=0.2) if rtsp else None
                    if frame is not None:
                        current_frame = frame
                    display = current_frame.copy()
                    cv2.putText(
                        display,
                        f"Enter=capture  ESC=quit  next={point}",
                        (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        display,
                        status_text,
                        (18, 66),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0) if not busy.is_set() else (0, 165, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if roi:
                        x, y, w, h = clamp_roi(roi, display)
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 255), 2)
                    cv2.imshow(window_name, display)

                    cv_key = cv2.waitKey(1) & 0xFF
                    event = key_listener.get_nowait()
                    if cv_key == 27 or event == "quit":
                        stop_requested = True
                    elif cv_key in (10, 13) or event == "capture":
                        if busy.is_set():
                            logging.info("capture ignored: recognition is still running")
                        else:
                            capture_frame = current_frame.copy()
                            worker_thread = threading.Thread(
                                target=capture_worker,
                                args=(point, capture_frame),
                                daemon=True,
                            )
                            worker_thread.start()
                            point += 1
            finally:
                key_listener.stop()
                if worker_thread and worker_thread.is_alive():
                    logging.info("waiting for current recognition to finish...")
                    worker_thread.join(timeout=args.timeout + 10.0)
                cv2.destroyWindow(window_name)
                if rtsp:
                    rtsp.close()
                if robot:
                    try:
                        robot.disconnect()
                    except Exception:
                        pass
                    try:
                        robot.shutdown()
                    except Exception:
                        pass
            return 0

        for point in range(1, args.points + 1):
            if args.auto:
                logging.info("auto capture point %d after %.1fs", point, args.interval)
                time.sleep(args.interval)
            else:
                input(f"Point {point}: aim the camera at the meter, then press Enter to capture...")

            if args.camera_source == "rtsp":
                frame = rtsp.read(timeout_s=5.0) if rtsp else None
            else:
                frame, _ = latest.get()
            if frame is None:
                logging.error("point %d skipped: no frame", point)
                continue

            process_capture(
                point,
                frame,
                roi,
                capture_dir,
                writer,
                f,
                vlm,
                audio,
                args.no_tts,
                args.speech_template,
            )

    try:
        if rtsp:
            rtsp.close()
        if sensor:
            sensor.unsubscribe_rgbd_color_image()
            sensor.close_rgbd_camera()
        if robot:
            try:
                robot.close_channel_switch()
            except Exception:
                pass
            robot.disconnect()
            robot.shutdown()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
