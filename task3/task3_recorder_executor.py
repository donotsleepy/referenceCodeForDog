#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task3 recorder/executor for the MagicDog competition flow.

Record mode is a calibration helper:
  - Drive the dog with keyboard joystick commands.
  - Mark navigation waypoints from the current localization pose.
  - Mark head poses and capture points.
  - Save a JSON task script.

Execute mode is fully automatic:
  - Read the JSON task script.
  - Execute navigation, joystick segments, head moves, captures, recognition,
    TTS, and evidence logging step by step.

The default network settings match example/python_viz/nav_viz.py:
  local_ip=192.168.55.10, robot_ip=192.168.55.200, RTSP port=8082.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import math
import os
import re
import select
import signal
import sys
import termios
import time
import tty
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib import error, request

import cv2
import numpy as np


SDK_ROOT = Path(__file__).resolve().parents[2]
TASK3_ROOT = SDK_ROOT / "competition" / "task3"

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


def status_ok(status: Any) -> bool:
    return magicdog is not None and status.code == magicdog.ErrorCode.OK


def sdk_features_motion_slam() -> Any:
    motion = magicdog.SdkFeature.HIGH_LEVEL_MOTION
    slam = magicdog.SdkFeature.SLAM_NAVIGATION
    try:
        return motion | slam
    except TypeError:
        combined = int(motion) | int(slam)
        try:
            return magicdog.SdkFeature(combined)
        except (TypeError, ValueError):
            return magicdog.SdkFeature.ALL


def parse_roi(text: str | None) -> Optional[Tuple[int, int, int, int]]:
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be x,y,width,height")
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


def crop_roi(
    frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]
) -> tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    if roi is None:
        return frame.copy(), None
    x, y, w, h = clamp_roi(roi, frame)
    return frame[y : y + h, x : x + w].copy(), (x, y, w, h)


def roi_from_step(step: dict[str, Any]) -> Optional[Tuple[int, int, int, int]]:
    roi = step.get("roi")
    if roi in (None, "", []):
        return None
    if isinstance(roi, str):
        return parse_roi(roi)
    if isinstance(roi, (list, tuple)) and len(roi) == 4:
        return tuple(int(v) for v in roi)
    raise ValueError(f"invalid ROI in step {step.get('name', step.get('type'))}: {roi}")


def deg_to_rad_if_needed(value: float, unit: str) -> float:
    return math.radians(value) if unit == "deg" else value


def map_image_bytes_to_array(map_image_data) -> Optional[np.ndarray]:
    width = int(map_image_data.width)
    height = int(map_image_data.height)
    raw = map_image_data.image
    if hasattr(raw, "__iter__") and not isinstance(raw, (str, bytes)):
        raw = bytes(raw)
    if len(raw) != width * height:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width))


def route_points_to_steps(script: dict[str, Any], default_nav_timeout: float = 40.0) -> list[dict[str, Any]]:
    """Expand the GUI route_points format into executor steps."""
    route_points = script.get("route_points") or []
    if not route_points:
        return list(script.get("steps", []))

    steps: list[dict[str, Any]] = []
    map_name = str(script.get("map_name", "")).strip()
    if map_name:
        steps.append({"type": "load_map", "name": f"load_map_{map_name}", "map_name": map_name})
    if script.get("auto_switch_location", True):
        steps.append({"type": "switch_location", "name": "switch_to_location"})
    init_pose = script.get("init_pose")
    if isinstance(init_pose, dict):
        steps.append(
            {
                "type": "init_pose",
                "name": "init_pose",
                "x": float(init_pose.get("x", 0.0)),
                "y": float(init_pose.get("y", 0.0)),
                "yaw": float(init_pose.get("yaw", 0.0)),
            }
        )
    if script.get("auto_activate_navigation", True):
        steps.append({"type": "activate_navigation", "name": "activate_navigation"})

    for index, point in enumerate(route_points, start=1):
        point_name = str(point.get("name") or f"point_{index}")
        steps.append(
            {
                "type": "nav_to",
                "name": point_name,
                "x": float(point.get("x", 0.0)),
                "y": float(point.get("y", 0.0)),
                "yaw": float(point.get("yaw", 0.0)),
                "timeout": float(point.get("timeout", default_nav_timeout)),
            }
        )
        wait_s = float(point.get("wait", 0.0) or 0.0)
        if wait_s > 0:
            steps.append({"type": "sleep", "name": f"{point_name}_wait", "seconds": wait_s})
        for action_index, action in enumerate(point.get("actions", []), start=1):
            if not isinstance(action, dict):
                continue
            step = dict(action)
            step.setdefault("name", f"{point_name}_{step.get('type', 'action')}_{action_index}")
            steps.append(step)
    return steps


class RtspFrameSource:
    def __init__(self, url: str) -> None:
        self.url = url
        self.cap: Optional[cv2.VideoCapture] = None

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


@dataclass
class VlmReading:
    value: str
    confidence: float = 0.0
    label: str = ""


@dataclass
class VlmResult:
    value: str
    confidence: float
    raw_response: str
    readings: List[VlmReading] = field(default_factory=list)


VLM_PROMPT = (
    "You are reading one image that may contain one or more temperature meters, thermometers, "
    "electronic displays, instrument panels, or seven-segment numeric displays. "
    "Find every clearly visible main temperature/numeric reading in the image. "
    "Return exactly one compact JSON object. The JSON object must contain a key named readings. "
    "readings must be a list. Each item must contain value and confidence. "
    "Each value must copy the actual visible main reading only, using digits, decimal point, plus sign, or minus sign. "
    "Pay special attention to a + or - sign immediately before the digits. Include the sign only when it is visible. "
    "Carefully check for a small decimal point between digits. If a decimal point is visible, include it. "
    "Ignore unit marks such as C, F, ℃, °C, degree, percent, or any small text below or beside the main reading. "
    "Do not convert unit marks or symbols into digits. Do not include units. "
    "Do not guess from labels or surrounding text. "
    "When multiple meters are visible, return all clear readings from left to right, then top to bottom. "
    "If no clear reading is visible, return an empty readings list. "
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
        if not readings:
            return VlmResult(value="?", confidence=0.0, raw_response=text, readings=[])
        value = ",".join(reading.value for reading in readings)
        confidence = sum(reading.confidence for reading in readings) / float(len(readings))
        confidence = max(0.0, min(1.0, confidence))
        return VlmResult(value=value, confidence=confidence, raw_response=text, readings=readings)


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


def meter_speech_text(template: str, name: str, result: VlmResult) -> str:
    if not result.readings:
        return f"{name}，未识别到仪表数值"
    if len(result.readings) > 1:
        values = "，".join(f"{reading.value}度" for reading in result.readings)
        return f"{name}，识别到{len(result.readings)}个仪表数值，分别为{values}"
    return template.format(name=name, value=result.value, confidence=f"{result.confidence:.2f}")


@dataclass
class LeakResult:
    present: bool
    area_ratio: float
    # Internal detection hint only. The task result is present/absent.
    color: str
    raw_response: str


def detect_colored_leak(
    image_bgr: np.ndarray,
    color: str = "auto",
    min_area_ratio: float = 0.03,
) -> tuple[LeakResult, np.ndarray]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, np.array([0, 60, 60]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 60, 60]), np.array([180, 255, 255]))
    red = cv2.bitwise_or(red1, red2)
    green = cv2.inRange(hsv, np.array([35, 60, 60]), np.array([85, 255, 255]))

    masks = {"red": red, "green": green}
    if color in masks:
        chosen_color = color
        mask = masks[color]
    else:
        red_ratio = float(cv2.countNonZero(red)) / float(red.size)
        green_ratio = float(cv2.countNonZero(green)) / float(green.size)
        chosen_color = "red" if red_ratio >= green_ratio else "green"
        mask = masks[chosen_color]

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    area_ratio = float(cv2.countNonZero(mask)) / float(mask.size)
    present = area_ratio >= min_area_ratio

    annotated = image_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) < 80:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(
        annotated,
        f"leak={present} ratio={area_ratio:.3f}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 255) if present else (0, 180, 0),
        2,
        cv2.LINE_AA,
    )
    result = LeakResult(
        present=present,
        area_ratio=area_ratio,
        color=chosen_color,
        raw_response=json.dumps(
            {"present": present, "area_ratio": area_ratio},
            ensure_ascii=False,
        ),
    )
    return result, annotated


class MagicDogTask3:
    def __init__(self, local_ip: str, robot_ip: str, no_robot: bool = False) -> None:
        self.local_ip = local_ip
        self.robot_ip = robot_ip
        self.no_robot = no_robot
        self.robot = None
        self.high = None
        self.slam = None
        self.audio = None
        self.connected = False
        self.joystick_enabled = False

    def connect(self) -> None:
        if self.no_robot:
            logging.warning("no-robot mode: SDK connection skipped")
            return
        if magicdog is None:
            raise RuntimeError(
                "Cannot import magicdog_python. Set PYTHONPATH/LD_LIBRARY_PATH to lib/x86_64. "
                f"Import error: {_MAGICDOG_IMPORT_ERROR}"
            )
        self.robot = magicdog.MagicRobot()
        features = sdk_features_motion_slam()
        logging.info(
            "initializing GrpcOnly: local_ip=%s robot_ip=%s features=motion|slam",
            self.local_ip,
            self.robot_ip,
        )
        if not self.robot.initialize_grpc_only(self.local_ip, features, self.robot_ip):
            raise RuntimeError("initialize_grpc_only failed")
        st = self.robot.connect()
        if not status_ok(st):
            raise RuntimeError(f"connect failed: code={st.code} message={st.message}")
        st = self.robot.set_motion_control_level(magicdog.ControllerLevel.HIGH_LEVEL)
        if not status_ok(st):
            raise RuntimeError(f"set_motion_control_level failed: code={st.code} message={st.message}")
        self.high = self.robot.get_high_level_motion_controller()
        self.slam = self.robot.get_slam_nav_controller()
        try:
            if hasattr(self.slam, "initialize"):
                self.slam.initialize()
        except Exception as exc:
            logging.debug("slam initialize skipped: %s", exc)
        self.enable_joystick(strict=False)
        try:
            self.audio = self.robot.get_audio_controller()
            self.audio.initialize()
        except Exception as exc:
            self.audio = None
            logging.warning("audio setup skipped: %s", exc)
        self.connected = True

    def enable_joystick(self, strict: bool = True) -> bool:
        if self.no_robot:
            self.joystick_enabled = True
            return True
        try:
            st = self.high.enable_joy_stick()
        except Exception as exc:
            self.joystick_enabled = False
            if strict:
                raise RuntimeError(f"enable_joy_stick failed: {exc}") from exc
            logging.warning("enable_joy_stick warning: %s", exc)
            return False
        ok = st is None or status_ok(st)
        self.joystick_enabled = ok
        if not ok:
            msg = f"enable_joy_stick failed: code={st.code} message={st.message}"
            if strict:
                raise RuntimeError(msg)
            logging.warning(msg)
        return ok

    def disconnect(self) -> None:
        try:
            self.stop_motion()
        except Exception:
            pass
        try:
            if self.high:
                st = self.high.disable_joy_stick()
                if st is None or status_ok(st):
                    self.joystick_enabled = False
        except Exception:
            pass
        try:
            if self.audio:
                self.audio.shutdown()
        except Exception:
            pass
        try:
            if self.robot:
                self.robot.disconnect()
                self.robot.shutdown()
        except Exception:
            pass
        self.connected = False

    def set_nav_gait(self) -> None:
        if self.no_robot:
            return
        st = self.high.set_gait(magicdog.GaitMode.GAIT_DOWN_CLIMB_STAIRS)
        if not status_ok(st):
            raise RuntimeError(f"set nav gait failed: code={st.code} message={st.message}")

    def set_stand_gait(self) -> None:
        if self.no_robot:
            return
        st = self.high.set_gait(magicdog.GaitMode.GAIT_STAND_R)
        if not status_ok(st):
            raise RuntimeError(f"set stand gait failed: code={st.code} message={st.message}")

    def recovery_stand(self, settle_s: float = 3.0) -> None:
        if self.no_robot:
            logging.info("no-robot recovery_stand")
            return
        st = self.high.execute_trick(magicdog.TrickAction.ACTION_RECOVERY_STAND)
        if not status_ok(st):
            raise RuntimeError(f"recovery_stand failed: code={st.code} message={st.message}")
        time.sleep(max(0.0, settle_s))
        self.set_stand_gait()
        self.enable_joystick(strict=False)

    def prepare_manual_drive(self) -> None:
        if self.no_robot:
            return
        self.set_nav_gait()
        self.enable_joystick(strict=False)

    def send_joystick(self, lx: float, ly: float, rx: float, ry: float = 0.0) -> None:
        if self.no_robot:
            logging.info("no-robot joystick lx=%.2f ly=%.2f rx=%.2f ry=%.2f", lx, ly, rx, ry)
            return
        if not self.joystick_enabled:
            self.enable_joystick(strict=False)
        cmd = magicdog.JoystickCommand()
        cmd.left_x_axis = max(-1.0, min(1.0, lx))
        cmd.left_y_axis = max(-1.0, min(1.0, ly))
        cmd.right_x_axis = max(-1.0, min(1.0, rx))
        cmd.right_y_axis = max(-1.0, min(1.0, ry))
        st = self.high.send_joystick_command(cmd)
        if not status_ok(st):
            self.joystick_enabled = False
            self.enable_joystick(strict=False)
            st = self.high.send_joystick_command(cmd)
        if not status_ok(st):
            logging.warning("joystick failed: code=%s message=%s", st.code, st.message)

    def stop_motion(self) -> None:
        self.send_joystick(0.0, 0.0, 0.0, 0.0)

    def set_head(self, roll: float, pitch: float, yaw: float, unit: str = "rad") -> None:
        if self.no_robot:
            logging.info("no-robot set_head roll=%.3f pitch=%.3f yaw=%.3f %s", roll, pitch, yaw, unit)
            return
        e = magicdog.EulerAngles()
        e.roll = deg_to_rad_if_needed(float(roll), unit)
        e.pitch = deg_to_rad_if_needed(float(pitch), unit)
        e.yaw = deg_to_rad_if_needed(float(yaw), unit)
        st = self.high.set_head_position(e)
        if not status_ok(st):
            raise RuntimeError(f"set_head failed: code={st.code} message={st.message}")

    def get_head(self) -> Optional[tuple[float, float, float]]:
        if self.no_robot:
            return (0.0, 0.0, 0.0)
        st, e = self.high.get_current_head_position()
        if not status_ok(st):
            logging.warning("get_head failed: code=%s message=%s", st.code, st.message)
            return None
        return float(e.roll), float(e.pitch), float(e.yaw)

    def get_pose(self) -> Optional[tuple[float, float, float]]:
        if self.no_robot:
            return (0.0, 0.0, 0.0)
        st, loc = self.slam.get_current_localization_info()
        if not status_ok(st):
            logging.warning("get localization failed: code=%s message=%s", st.code, st.message)
            return None
        if hasattr(loc, "is_localization") and not loc.is_localization:
            logging.warning("localization is not ready")
            return None
        pose = loc.pose
        return float(pose.position[0]), float(pose.position[1]), float(pose.orientation[2])

    def init_pose(self, x: float, y: float, yaw: float) -> None:
        if self.no_robot:
            logging.info("no-robot init_pose x=%.3f y=%.3f yaw=%.3f", x, y, yaw)
            return
        p = magicdog.Pose3DEuler()
        p.position = [float(x), float(y), 0.0]
        p.orientation = [0.0, 0.0, float(yaw)]
        st = self.slam.init_pose(p)
        if not status_ok(st):
            raise RuntimeError(f"init_pose failed: code={st.code} message={st.message}")
        time.sleep(1.0)

    def load_map(self, name: str) -> None:
        if self.no_robot:
            logging.info("no-robot load_map %s", name)
            return
        st = self.slam.load_map(name)
        if not status_ok(st):
            message = str(getattr(st, "message", ""))
            if "已经是默认地图" in message or "already" in message.lower():
                logging.info("load_map skipped: %s", message)
                return
            raise RuntimeError(f"load_map failed: code={st.code} message={st.message}")

    def delete_map(self, name: str) -> None:
        if self.no_robot:
            logging.info("no-robot delete_map %s", name)
            return
        st = self.slam.delete_map(name)
        if not status_ok(st):
            raise RuntimeError(f"delete_map failed: code={st.code} message={st.message}")

    def start_mapping(self) -> None:
        if self.no_robot:
            logging.info("no-robot start_mapping")
            return
        st = self.slam.start_mapping()
        if not status_ok(st):
            raise RuntimeError(f"start_mapping failed: code={st.code} message={st.message}")

    def cancel_mapping(self) -> None:
        if self.no_robot:
            logging.info("no-robot cancel_mapping")
            return
        st = self.slam.cancel_mapping()
        if not status_ok(st):
            raise RuntimeError(f"cancel_mapping failed: code={st.code} message={st.message}")

    def save_map(self, name: str) -> None:
        if self.no_robot:
            logging.info("no-robot save_map %s", name)
            return
        st = self.slam.save_map(name)
        if not status_ok(st):
            raise RuntimeError(f"save_map failed: code={st.code} message={st.message}")

    def get_map_infos(self) -> tuple[str, list[Any]]:
        if self.no_robot:
            return "", []
        st, info = self.slam.get_all_map_info()
        if not status_ok(st):
            raise RuntimeError(f"get_all_map_info failed: code={st.code} message={st.message}")
        return str(info.current_map_name), list(info.map_infos)

    def get_map_raster(self, map_info) -> tuple[Optional[np.ndarray], tuple[float, float], float, str]:
        meta = map_info.map_meta_data
        arr = map_image_bytes_to_array(meta.map_image_data)
        origin = (float(meta.origin.position[0]), float(meta.origin.position[1]))
        resolution = float(meta.resolution) if float(meta.resolution) > 0 else 0.05
        return arr, origin, resolution, str(map_info.map_name)

    def switch_location(self) -> None:
        if self.no_robot:
            logging.info("no-robot switch_to_location")
            return
        st = self.slam.switch_to_location()
        if not status_ok(st):
            raise RuntimeError(f"switch_to_location failed: code={st.code} message={st.message}")

    def switch_idle(self) -> None:
        if self.no_robot:
            logging.info("no-robot switch_to_idle")
            return
        st = self.slam.switch_to_idle()
        if not status_ok(st):
            raise RuntimeError(f"switch_to_idle failed: code={st.code} message={st.message}")

    def activate_navigation(self) -> None:
        if self.no_robot:
            logging.info("no-robot activate_nav_mode")
            return
        st = self.slam.activate_nav_mode(magicdog.NavMode.GRID_MAP)
        if not status_ok(st):
            raise RuntimeError(f"activate_nav_mode failed: code={st.code} message={st.message}")
        time.sleep(0.5)

    def nav_to(self, name: str, x: float, y: float, yaw: float, timeout_s: float) -> None:
        logging.info("nav_to %s: x=%.3f y=%.3f yaw=%.3f timeout=%.1fs", name, x, y, yaw, timeout_s)
        if self.no_robot:
            time.sleep(min(0.5, timeout_s))
            return
        self.set_nav_gait()
        try:
            self.high.disable_joy_stick()
            self.joystick_enabled = False
        except Exception:
            pass
        target = magicdog.NavTarget()
        target.id = int(time.time() * 1000) % 100000
        target.frame_id = "map"
        target.goal = magicdog.Pose3DEuler()
        target.goal.position = [float(x), float(y), 0.0]
        target.goal.orientation = [0.0, 0.0, float(yaw)]
        st = self.slam.set_nav_target(target)
        if not status_ok(st):
            raise RuntimeError(f"set_nav_target failed: code={st.code} message={st.message}")
        self.wait_nav_done(timeout_s, target_x=float(x), target_y=float(y))

    def wait_nav_done(
        self,
        timeout_s: float,
        target_x: Optional[float] = None,
        target_y: Optional[float] = None,
    ) -> None:
        deadline = time.time() + timeout_s
        seen_running = False
        none_after_running = 0
        last_pose_log = 0.0
        while time.time() < deadline:
            st, nav = self.slam.get_nav_task_status()
            if not status_ok(st):
                logging.warning("nav status failed: code=%s message=%s", st.code, st.message)
                time.sleep(0.5)
                continue
            logging.info("nav status: id=%s status=%s message=%s", nav.id, nav.status, nav.message)
            now = time.time()
            if target_x is not None and target_y is not None and now - last_pose_log >= 2.0:
                pose = self.get_pose()
                if pose:
                    dist = math.hypot(float(target_x) - pose[0], float(target_y) - pose[1])
                    logging.info(
                        "nav progress: pose=(%.3f, %.3f) yaw=%.3f target=(%.3f, %.3f) dist=%.3fm",
                        pose[0],
                        pose[1],
                        pose[2],
                        target_x,
                        target_y,
                        dist,
                    )
                last_pose_log = now
            if nav.status == magicdog.NavStatusType.RUNNING:
                seen_running = True
                none_after_running = 0
            if nav.status == magicdog.NavStatusType.END_SUCCESS:
                return
            if nav.status == magicdog.NavStatusType.END_FAILED:
                raise RuntimeError(f"navigation failed: {nav.message}")
            if seen_running and nav.status == magicdog.NavStatusType.NONE:
                none_after_running += 1
                if none_after_running >= 2:
                    raise RuntimeError(
                        "navigation stopped before END_SUCCESS/END_FAILED; "
                        f"last message: {nav.message}"
                    )
            time.sleep(0.5)
        raise TimeoutError(f"navigation timeout after {timeout_s:.1f}s")

    def get_nav_status_text(self) -> str:
        if self.no_robot:
            return "no-robot"
        st, nav = self.slam.get_nav_task_status()
        if not status_ok(st):
            return f"query failed: {st.message}"
        return f"id={nav.id} status={nav.status} {nav.message}"

    def speak(self, text: str, tts_id: Optional[str] = None) -> None:
        if not text:
            return
        if self.no_robot:
            logging.info("no-robot speak: %s", text)
            return
        if self.audio is None:
            logging.warning("audio unavailable; skipped TTS: %s", text)
            return
        cmd = magicdog.TtsCommand()
        cmd.id = tts_id or f"task3_{int(time.time() * 1000)}"
        cmd.content = text
        cmd.priority = magicdog.TtsPriority.HIGH
        cmd.mode = magicdog.TtsMode.CLEARTOP
        st = self.audio.play(cmd)
        if not status_ok(st):
            logging.warning("TTS failed: code=%s message=%s", st.code, st.message)
        else:
            logging.info("TTS sent: %s", text)


class CsvLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.exists = self.path.exists()
        self.f = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.f)
        if not self.exists:
            self.writer.writerow(
                [
                    "timestamp",
                    "step_type",
                    "name",
                    "result",
                    "confidence_or_ratio",
                    "raw_image",
                    "crop_image",
                    "result_image",
                    "raw_response",
                ]
            )

    def log(
        self,
        step_type: str,
        name: str,
        result: str,
        score: float,
        raw_image: Path,
        crop_image: Path,
        result_image: Path,
        raw_response: str,
    ) -> None:
        self.writer.writerow(
            [
                datetime.now().isoformat(timespec="seconds"),
                step_type,
                name,
                result,
                f"{score:.4f}",
                raw_image,
                crop_image,
                result_image,
                raw_response,
            ]
        )
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def save_capture_files(
    frame: np.ndarray,
    crop: np.ndarray,
    result_img: np.ndarray,
    raw_response: str,
    capture_dir: Path,
    name: str,
) -> tuple[Path, Path, Path, Path]:
    capture_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "capture"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = capture_dir / f"{safe}_{ts}_raw.jpg"
    crop_path = capture_dir / f"{safe}_{ts}_crop.jpg"
    result_path = capture_dir / f"{safe}_{ts}_result.jpg"
    response_path = capture_dir / f"{safe}_{ts}_response.txt"
    cv2.imwrite(str(raw_path), frame)
    cv2.imwrite(str(crop_path), crop)
    cv2.imwrite(str(result_path), result_img)
    response_path.write_text(raw_response, encoding="utf-8")
    return raw_path, crop_path, result_path, response_path


def annotate_meter(
    frame: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    value: str,
    confidence: float,
) -> np.ndarray:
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


class TaskExecutor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.script_path = Path(args.script)
        self.script = json.loads(self.script_path.read_text(encoding="utf-8"))
        self.steps = route_points_to_steps(self.script, args.nav_timeout)
        self.local_ip = args.local_ip or self.script.get("local_ip") or "192.168.55.10"
        self.robot_ip = args.robot_ip or self.script.get("robot_ip") or "192.168.55.200"
        self.rtsp_url = args.rtsp_url or self.script.get("rtsp_url") or f"rtsp://{self.robot_ip}:{args.rtsp_port}"
        self.capture_dir = Path(args.capture_dir)
        self.log_csv = Path(args.log_csv)
        self.dog = MagicDogTask3(self.local_ip, self.robot_ip, no_robot=args.no_robot)
        self.rtsp: Optional[RtspFrameSource] = None
        self.vlm_provider = args.vlm_provider or self.script.get("vlm_provider") or "ollama"
        model = args.model or self.script.get("model") or "qwen2.5vl:3b"
        max_side = args.vlm_max_side
        min_side = args.vlm_min_side
        if self.vlm_provider == "qwen-cloud":
            if not args.qwen_api_key:
                raise RuntimeError("qwen-cloud requires an API key. Run: export DASHSCOPE_API_KEY='your_api_key'")
            if model == "qwen2.5vl:3b":
                model = "qwen-vl-max"
            if max_side == 960:
                max_side = 1600
            if min_side == 900:
                min_side = 0
            self.vlm: BaseVlmClient = QwenCloudVlmClient(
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
            self.vlm = OllamaVlmClient(
                args.ollama_url,
                model,
                args.timeout,
                max_side,
                min_side,
                args.force_one_decimal,
            )
        logging.info(
            "using VLM provider=%s model=%s max_side=%s min_side=%s",
            self.vlm_provider,
            self.vlm.model,
            self.vlm.max_side,
            self.vlm.min_side,
        )
        if self.vlm_provider == "qwen-cloud":
            logging.info("qwen cloud url=%s no_proxy=%s", args.qwen_url, args.no_proxy)
        self.csv = CsvLogger(self.log_csv)

    def run(self) -> int:
        logging.info("loading script: %s", self.script_path)
        self.dog.connect()
        self.rtsp = RtspFrameSource(self.rtsp_url)
        first = self.rtsp.open()
        logging.info("RTSP ready: %s %sx%s", self.rtsp_url, first.shape[1], first.shape[0])
        try:
            for index, step in enumerate(self.steps, start=1):
                step_type = str(step.get("type", "")).strip()
                name = str(step.get("name", f"step_{index}"))
                logging.info("step %d/%d: %s %s", index, len(self.steps), step_type, name)
                self.execute_step(step_type, name, step)
        finally:
            self.csv.close()
            if self.rtsp:
                self.rtsp.close()
            self.dog.disconnect()
        return 0

    def execute_step(self, step_type: str, name: str, step: dict[str, Any]) -> None:
        if step_type == "sleep":
            time.sleep(float(step.get("seconds", 1.0)))
        elif step_type == "speak":
            self.dog.speak(str(step.get("text", "")))
        elif step_type == "load_map":
            self.dog.load_map(str(step["map_name"]))
        elif step_type == "switch_location":
            self.dog.switch_location()
        elif step_type == "activate_navigation":
            self.dog.activate_navigation()
        elif step_type == "init_pose":
            self.dog.init_pose(float(step["x"]), float(step["y"]), float(step["yaw"]))
        elif step_type == "nav_to":
            self.dog.nav_to(
                name,
                float(step["x"]),
                float(step["y"]),
                float(step["yaw"]),
                float(step.get("timeout", self.args.nav_timeout)),
            )
        elif step_type == "joystick":
            self.execute_joystick(step)
        elif step_type == "set_head":
            self.dog.set_head(
                float(step.get("roll", 0.0)),
                float(step.get("pitch", 0.0)),
                float(step.get("yaw", 0.0)),
                str(step.get("unit", "rad")),
            )
            time.sleep(float(step.get("settle", 0.4)))
        elif step_type == "capture_meter":
            self.capture_meter(name, step)
        elif step_type == "capture_leak":
            self.capture_leak(name, step)
        else:
            raise ValueError(f"unknown step type: {step_type}")

    def execute_joystick(self, step: dict[str, Any]) -> None:
        self.dog.set_nav_gait()
        duration = float(step.get("duration", 0.0))
        lx = float(step.get("left_x", 0.0))
        ly = float(step.get("left_y", 0.0))
        rx = float(step.get("right_x", 0.0))
        ry = float(step.get("right_y", 0.0))
        deadline = time.time() + max(0.0, duration)
        while time.time() < deadline:
            self.dog.send_joystick(lx, ly, rx, ry)
            time.sleep(0.05)
        self.dog.stop_motion()

    def read_frame(self) -> np.ndarray:
        if self.rtsp is None:
            raise RuntimeError("RTSP source not initialized")
        frame = self.rtsp.read(timeout_s=5.0)
        if frame is None:
            raise RuntimeError("no RTSP frame received")
        return frame

    def capture_meter(self, name: str, step: dict[str, Any]) -> None:
        roi = roi_from_step(step)
        retries = int(step.get("retry", step.get("retries", 1)))
        threshold = float(step.get("min_confidence", self.args.min_confidence))
        result = VlmResult(value="?", confidence=0.0, raw_response="")
        frame = crop = result_img = None
        used_roi = None
        for attempt in range(1, retries + 1):
            frame = self.read_frame()
            crop, used_roi = crop_roi(frame, roi)
            model_input = self.vlm.prepare_image_for_vlm(crop)
            try:
                result = self.vlm.recognize_meter(model_input)
            except Exception as exc:
                logging.exception("meter recognition failed on %s attempt %d", name, attempt)
                result = VlmResult(value="?", confidence=0.0, raw_response=str(exc))
            result_img = annotate_meter(frame, used_roi, result.value, result.confidence)
            logging.info("meter %s attempt %d: value=%s confidence=%.2f", name, attempt, result.value, result.confidence)
            logging.info("meter %s model raw response: %s", name, result.raw_response[:300])
            if result.value != "?" and result.confidence >= threshold:
                break
            time.sleep(float(step.get("retry_delay", 0.5)))
        assert frame is not None and crop is not None and result_img is not None
        model_input = self.vlm.prepare_image_for_vlm(crop)
        raw, crop_path, result_path, response_path = save_capture_files(
            frame, model_input, result_img, result.raw_response, self.capture_dir, name
        )
        self.csv.log(
            "capture_meter",
            name,
            result.value,
            result.confidence,
            raw,
            crop_path,
            result_path,
            response_path,
        )
        speech = str(step.get("speech", "当前仪表数值为{value}"))
        self.dog.speak(meter_speech_text(speech, name, result))

    def capture_leak(self, name: str, step: dict[str, Any]) -> None:
        roi = roi_from_step(step)
        frame = self.read_frame()
        crop, used_roi = crop_roi(frame, roi)
        result, crop_annotated = detect_colored_leak(
            crop,
            color=str(step.get("color", "auto")),
            min_area_ratio=float(step.get("min_area_ratio", self.args.leak_min_area_ratio)),
        )
        result_img = frame.copy()
        if used_roi:
            x, y, w, h = used_roi
            result_img[y : y + h, x : x + w] = crop_annotated
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        else:
            result_img = crop_annotated
        raw, crop_path, result_path, response_path = save_capture_files(
            frame, crop, result_img, result.raw_response, self.capture_dir, name
        )
        self.csv.log(
            "capture_leak",
            name,
            "present" if result.present else "absent",
            result.area_ratio,
            raw,
            crop_path,
            result_path,
            response_path,
        )
        if result.present:
            text = str(step.get("speech_present", "检测到存在泄漏"))
        else:
            text = str(step.get("speech_absent", "未检测到泄漏"))
        self.dog.speak(text.format(name=name, leak=result.present, area_ratio=f"{result.area_ratio:.3f}"))


class RawTerminal:
    def __enter__(self) -> "RawTerminal":
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    @staticmethod
    def read_key(timeout_s: float = 0.05) -> Optional[str]:
        readable, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if not readable:
            return None
        return sys.stdin.read(1)


class TaskRecorder:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.local_ip = args.local_ip
        self.robot_ip = args.robot_ip
        self.rtsp_url = args.rtsp_url or f"rtsp://{self.robot_ip}:{args.rtsp_port}"
        self.output = Path(args.output)
        self.capture_dir = Path(args.capture_dir)
        self.dog = MagicDogTask3(self.local_ip, self.robot_ip, no_robot=args.no_robot)
        self.rtsp: Optional[RtspFrameSource] = None
        self.steps: list[dict[str, Any]] = []
        self.axes = (0.0, 0.0, 0.0, 0.0)
        self.recording_joystick = False
        self.segment_start: Optional[float] = None
        self.segment_axes = (0.0, 0.0, 0.0, 0.0)
        self.head = [0.0, 0.0, 0.0]

    def run(self) -> int:
        if not sys.stdin.isatty():
            raise RuntimeError("record mode requires an interactive TTY")
        self.dog.connect()
        if self.args.skip_rtsp:
            logging.warning("RTSP skipped in record mode; capture_meter/capture_leak hotkeys will not save images")
        else:
            self.rtsp = RtspFrameSource(self.rtsp_url)
            first = self.rtsp.open()
            logging.info("RTSP ready: %s %sx%s", self.rtsp_url, first.shape[1], first.shape[0])
        self.print_help()
        try:
            with RawTerminal():
                last_send = 0.0
                while True:
                    key = RawTerminal.read_key(0.02)
                    if key:
                        if not self.handle_key(key):
                            break
                    if time.time() - last_send >= 0.05:
                        self.dog.send_joystick(*self.axes)
                        last_send = time.time()
        finally:
            self.finalize_joystick_segment()
            self.dog.stop_motion()
            if self.rtsp:
                self.rtsp.close()
            self.dog.disconnect()
            self.save_script()
        return 0

    def print_help(self) -> None:
        print(
            """
Task3 record mode keys:
  w/s/a/d   move forward/back/left/right
  t/g       turn left/right
  x         stop
  j         start/stop recording joystick segment
  i         record current localization as init_pose
  n         record current localization as nav_to
  [ / ]     head pitch down/up by --head-step radians
  \\         reset head to 0,0,0
  h         record current head as set_head
  m         capture current frame as capture_meter step
  l         capture current frame as capture_leak step
  p         append activate_navigation step
  o         append switch_location step
  q         save and quit
"""
        )

    def handle_key(self, key: str) -> bool:
        speed = float(self.args.speed)
        turn = float(self.args.turn_speed)
        if key == "q":
            return False
        if key == "w":
            self.set_axes(0.0, speed, 0.0, 0.0)
        elif key == "s":
            self.set_axes(0.0, -speed, 0.0, 0.0)
        elif key == "a":
            self.set_axes(-speed, 0.0, 0.0, 0.0)
        elif key == "d":
            self.set_axes(speed, 0.0, 0.0, 0.0)
        elif key == "t":
            self.set_axes(0.0, 0.0, -turn, 0.0)
        elif key == "g":
            self.set_axes(0.0, 0.0, turn, 0.0)
        elif key == "x":
            self.set_axes(0.0, 0.0, 0.0, 0.0)
        elif key == "j":
            self.toggle_joystick_recording()
        elif key == "i":
            self.record_pose("init_pose")
        elif key == "n":
            self.record_pose("nav_to")
        elif key == "[":
            self.adjust_head(-float(self.args.head_step))
        elif key == "]":
            self.adjust_head(float(self.args.head_step))
        elif key == "\\":
            self.head = [0.0, 0.0, 0.0]
            self.dog.set_head(*self.head)
        elif key == "h":
            self.record_head()
        elif key == "m":
            self.capture_step("capture_meter")
        elif key == "l":
            self.capture_step("capture_leak")
        elif key == "p":
            self.steps.append({"type": "activate_navigation", "name": f"activate_nav_{len(self.steps) + 1}"})
            logging.info("recorded activate_navigation")
        elif key == "o":
            self.steps.append({"type": "switch_location", "name": f"switch_location_{len(self.steps) + 1}"})
            logging.info("recorded switch_location")
        return True

    def set_axes(self, lx: float, ly: float, rx: float, ry: float) -> None:
        new_axes = (lx, ly, rx, ry)
        if self.recording_joystick and new_axes != self.axes:
            self.finalize_joystick_segment()
            self.segment_start = time.time()
            self.segment_axes = new_axes
        self.axes = new_axes
        logging.info("axes lx=%.2f ly=%.2f rx=%.2f ry=%.2f", lx, ly, rx, ry)

    def toggle_joystick_recording(self) -> None:
        if self.recording_joystick:
            self.finalize_joystick_segment()
            self.recording_joystick = False
            logging.info("joystick recording stopped")
        else:
            self.recording_joystick = True
            self.segment_start = time.time()
            self.segment_axes = self.axes
            logging.info("joystick recording started")

    def finalize_joystick_segment(self) -> None:
        if not self.recording_joystick or self.segment_start is None:
            return
        duration = time.time() - self.segment_start
        lx, ly, rx, ry = self.segment_axes
        if duration >= 0.1 and any(abs(v) > 1e-6 for v in (lx, ly, rx, ry)):
            step = {
                "type": "joystick",
                "name": f"joystick_{len(self.steps) + 1}",
                "duration": round(duration, 3),
                "left_x": round(lx, 3),
                "left_y": round(ly, 3),
                "right_x": round(rx, 3),
                "right_y": round(ry, 3),
            }
            self.steps.append(step)
            logging.info("recorded %s", step)
        self.segment_start = None

    def record_pose(self, step_type: str) -> None:
        pose = self.dog.get_pose()
        if pose is None:
            return
        x, y, yaw = pose
        step: dict[str, Any] = {
            "type": step_type,
            "name": f"{step_type}_{len(self.steps) + 1}",
            "x": round(x, 4),
            "y": round(y, 4),
            "yaw": round(yaw, 4),
        }
        if step_type == "nav_to":
            step["timeout"] = float(self.args.nav_timeout)
        self.steps.append(step)
        logging.info("recorded %s", step)

    def adjust_head(self, pitch_delta: float) -> None:
        self.head[1] += pitch_delta
        self.dog.set_head(*self.head)
        logging.info("head roll=%.3f pitch=%.3f yaw=%.3f", *self.head)

    def record_head(self) -> None:
        head = self.dog.get_head()
        if head is not None:
            self.head = [head[0], head[1], head[2]]
        step = {
            "type": "set_head",
            "name": f"head_{len(self.steps) + 1}",
            "roll": round(self.head[0], 4),
            "pitch": round(self.head[1], 4),
            "yaw": round(self.head[2], 4),
            "unit": "rad",
            "settle": 0.4,
        }
        self.steps.append(step)
        logging.info("recorded %s", step)

    def capture_step(self, step_type: str) -> None:
        if self.rtsp is None:
            return
        frame = self.rtsp.read(timeout_s=5.0)
        if frame is None:
            logging.warning("capture skipped: no frame")
            return
        roi = parse_roi(self.args.meter_roi if step_type == "capture_meter" else self.args.leak_roi)
        crop, used_roi = crop_roi(frame, roi)
        name = f"{step_type}_{len(self.steps) + 1}"
        result_img = frame.copy()
        if used_roi:
            x, y, w, h = used_roi
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 220, 255), 2)
        save_capture_files(frame, crop, result_img, "record_only", self.capture_dir, name)
        if step_type == "capture_meter":
            step = {
                "type": "capture_meter",
                "name": name,
                "roi": list(used_roi) if used_roi else None,
                "retries": int(self.args.capture_retries),
                "min_confidence": float(self.args.min_confidence),
                "speech": "当前仪表数值为{value}",
            }
        else:
            step = {
                "type": "capture_leak",
                "name": name,
                "roi": list(used_roi) if used_roi else None,
                "color": self.args.leak_color,
                "min_area_ratio": float(self.args.leak_min_area_ratio),
                "speech_present": "检测到存在泄漏",
                "speech_absent": "未检测到泄漏",
            }
        self.steps.append(step)
        logging.info("recorded %s", step)

    def save_script(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        script = {
            "version": 1,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "local_ip": self.local_ip,
            "robot_ip": self.robot_ip,
            "rtsp_url": self.rtsp_url,
            "notes": "Generated by task3_recorder_executor.py record mode. Edit waypoints/ROI if needed.",
            "steps": self.steps,
        }
        self.output.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
        logging.info("saved script: %s (%d steps)", self.output, len(self.steps))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MagicDog Task3 recorder/executor")
    sub = parser.add_subparsers(dest="mode", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--local-ip", default="192.168.55.10", help="PC IP on robot network")
        p.add_argument("--robot-ip", default="192.168.55.200", help="Robot eame_app gRPC host")
        p.add_argument("--rtsp-port", type=int, default=8082, help="RTSP port on robot")
        p.add_argument("--rtsp-url", default="", help="default: rtsp://<robot-ip>:<rtsp-port>")
        p.add_argument("--capture-dir", default=str(TASK3_ROOT / "captures"))
        p.add_argument("--no-robot", action="store_true", help="debug without MagicDog SDK connection")

    rec = sub.add_parser("record", help="record a task3 JSON script")
    add_common(rec)
    rec.add_argument("--output", default=str(TASK3_ROOT / "scripts" / "task3_recorded.json"))
    rec.add_argument("--skip-rtsp", action="store_true", help="enter record mode without opening the camera stream")
    rec.add_argument("--speed", type=float, default=0.25, help="keyboard linear joystick value")
    rec.add_argument("--turn-speed", type=float, default=0.25, help="keyboard turn joystick value")
    rec.add_argument("--head-step", type=float, default=0.08, help="head pitch adjustment in radians")
    rec.add_argument("--meter-roi", default="", help="default ROI for recorded meter captures: x,y,w,h")
    rec.add_argument("--leak-roi", default="", help="default ROI for recorded leak captures: x,y,w,h")
    rec.add_argument("--capture-retries", type=int, default=2)
    rec.add_argument("--min-confidence", type=float, default=0.55)
    rec.add_argument("--leak-color", default="auto", choices=("auto", "red", "green"))
    rec.add_argument("--leak-min-area-ratio", type=float, default=0.03)
    rec.add_argument("--nav-timeout", type=float, default=40.0)

    exe = sub.add_parser("execute", help="execute a task3 JSON script automatically")
    add_common(exe)
    exe.add_argument("--script", default=str(TASK3_ROOT / "scripts" / "task3_recorded.json"))
    exe.add_argument("--log-csv", default=str(TASK3_ROOT / "logs" / "task3_results.csv"))
    exe.add_argument("--vlm-provider", default=None, choices=("ollama", "qwen-cloud"))
    exe.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate")
    exe.add_argument("--qwen-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
    exe.add_argument("--qwen-api-key", default=os.environ.get("DASHSCOPE_API_KEY", ""))
    exe.add_argument("--no-proxy", action="store_true", help="ignore HTTP proxy environment variables for qwen-cloud requests")
    exe.add_argument("--model", default="")
    exe.add_argument("--timeout", type=float, default=45.0, help="VLM request timeout")
    exe.add_argument("--vlm-max-side", type=int, default=960, help="resize image sent to VLM so the longest side is at most this many pixels")
    exe.add_argument("--vlm-min-side", type=int, default=900, help="upscale image sent to VLM so the longest side is at least this many pixels")
    exe.add_argument("--force-one-decimal", action="store_true", help="if the model returns an integer, insert a decimal point before the last digit")
    exe.add_argument("--min-confidence", type=float, default=0.55)
    exe.add_argument("--leak-min-area-ratio", type=float, default=0.03)
    exe.add_argument("--nav-timeout", type=float, default=40.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    runner: TaskRecorder | TaskExecutor
    if args.mode == "record":
        runner = TaskRecorder(args)
    else:
        runner = TaskExecutor(args)

    def handle_signal(signum, frame) -> None:
        logging.warning("signal %s received, exiting", signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, handle_signal)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
