#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2 meter reader GUI for MagicDog.

Features:
- RTSP live preview from the robot camera.
- Mouse ROI selection on the live image.
- Automatic meter/digit ROI detection.
- Seven-segment digit recognition with adjustable threshold mode.
- Optional local Ollama VLM recognition for cropped ROIs.
- Capture raw/result images and append CSV logs.
- Optional MagicDog TTS for recognized values.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import os
import re
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional, Tuple
from urllib import error, request

import cv2
import numpy as np
from PIL import Image, ImageTk


SDK_ROOT = Path(__file__).resolve().parents[2]
for candidate in (
    SDK_ROOT / "lib" / "x86_64",
    SDK_ROOT / "build",
):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))

try:
    import magicdog_python as magicdog
except ImportError:
    magicdog = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


DIGIT_SEGMENTS = {
    (1, 1, 1, 0, 1, 1, 1): "0",
    (0, 0, 1, 0, 0, 1, 0): "1",
    (1, 0, 1, 1, 1, 0, 1): "2",
    (1, 0, 1, 1, 0, 1, 1): "3",
    (0, 1, 1, 1, 0, 1, 0): "4",
    (1, 1, 0, 1, 0, 1, 1): "5",
    (1, 1, 0, 1, 1, 1, 1): "6",
    (1, 0, 1, 0, 0, 1, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
}

SEGMENT_NAMES = ("top", "upper_left", "upper_right", "middle", "lower_left", "lower_right", "bottom")


def status_ok(status) -> bool:
    return bool(magicdog and status and status.code == magicdog.ErrorCode.OK)


def sdk_features_for_tts():
    if magicdog is None:
        return None
    try:
        return magicdog.SdkFeature.HIGH_LEVEL_MOTION | magicdog.SdkFeature.SLAM_NAVIGATION
    except TypeError:
        combined = int(magicdog.SdkFeature.HIGH_LEVEL_MOTION) | int(magicdog.SdkFeature.SLAM_NAVIGATION)
        try:
            return magicdog.SdkFeature(combined)
        except (TypeError, ValueError):
            return magicdog.SdkFeature.ALL


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value)))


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


@dataclass
class DigitDebug:
    digit: str
    confidence: float
    states: Tuple[int, ...]
    ratios: Tuple[float, ...]
    box: Tuple[int, int, int, int]


@dataclass
class RecognitionResult:
    value: str
    confidence: float
    annotated: np.ndarray
    binary_roi: np.ndarray
    digit_debug: list[DigitDebug] = field(default_factory=list)
    roi: Optional[Tuple[int, int, int, int]] = None
    message: str = ""


@dataclass
class DisplayCandidate:
    roi: Tuple[int, int, int, int]
    score: float
    source: str
    result: Optional[RecognitionResult] = None

    @property
    def area(self) -> int:
        return self.roi[2] * self.roi[3]

    @property
    def center(self) -> Tuple[float, float]:
        x, y, w, h = self.roi
        return x + w / 2.0, y + h / 2.0


def clamp_roi(roi: Tuple[int, int, int, int], frame: np.ndarray) -> Tuple[int, int, int, int]:
    h_src, w_src = frame.shape[:2]
    x, y, w, h = roi
    x = clamp_int(x, 0, max(0, w_src - 1))
    y = clamp_int(y, 0, max(0, h_src - 1))
    w = clamp_int(w, 1, max(1, w_src - x))
    h = clamp_int(h, 1, max(1, h_src - y))
    return x, y, w, h


def crop_roi(frame: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = clamp_roi(roi, frame)
    return frame[y : y + h, x : x + w].copy()


class SevenSegmentRecognizer:
    def __init__(
        self,
        digit_count: int = 3,
        threshold_mode: str = "bright",
        segment_threshold: float = 0.35,
        detect_decimal: bool = False,
    ) -> None:
        self.digit_count = max(1, int(digit_count))
        self.threshold_mode = threshold_mode
        self.segment_threshold = float(segment_threshold)
        self.detect_decimal = detect_decimal

    def recognize(self, frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> RecognitionResult:
        if frame is None or frame.size == 0:
            raise ValueError("empty frame")

        h_src, w_src = frame.shape[:2]
        if roi:
            x, y, w, h = roi
            x = clamp_int(x, 0, w_src - 1)
            y = clamp_int(y, 0, h_src - 1)
            w = clamp_int(w, 1, w_src - x)
            h = clamp_int(h, 1, h_src - y)
            roi = (x, y, w, h)
            crop = frame[y : y + h, x : x + w]
        else:
            x, y, w, h = 0, 0, w_src, h_src
            roi = (x, y, w, h)
            crop = frame

        binary = self._threshold(crop)
        digit_boxes = self._digit_boxes(binary, self.digit_count)
        digits: list[str] = []
        debug_items: list[DigitDebug] = []

        for box in digit_boxes:
            bx, by, bw, bh = box
            digit_img = binary[by : by + bh, bx : bx + bw]
            digit, confidence, states, ratios = self._recognize_digit(digit_img)
            digits.append(digit)
            debug_items.append(
                DigitDebug(
                    digit=digit,
                    confidence=confidence,
                    states=states,
                    ratios=ratios,
                    box=(x + bx, y + by, bw, bh),
                )
            )

        value = "".join(digits)
        if self.detect_decimal and len(digit_boxes) > 1:
            value = self._insert_decimal_points(value, binary, digit_boxes)

        known_conf = [item.confidence for item in debug_items if item.digit != "?"]
        confidence = float(np.mean(known_conf)) if known_conf else 0.0
        annotated = self._annotate(frame, roi, value, confidence, debug_items)
        message = self._debug_message(debug_items)
        return RecognitionResult(
            value=value,
            confidence=confidence,
            annotated=annotated,
            binary_roi=binary,
            digit_debug=debug_items,
            roi=roi,
            message=message,
        )

    def _threshold(self, crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        mode = self.threshold_mode.lower()
        if mode == "adaptive_bright":
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -3
            )
        elif mode == "adaptive_dark":
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 3
            )
        elif mode == "dark":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        return binary

    def _digit_boxes(self, binary: np.ndarray, digit_count: int) -> list[Tuple[int, int, int, int]]:
        h, w = binary.shape[:2]
        x0, y0, x1, y1 = self._foreground_bounds(binary)
        if x1 <= x0 or y1 <= y0:
            x0 = int(w * 0.04)
            x1 = int(w * 0.96)
            y0 = int(h * 0.05)
            y1 = int(h * 0.95)

        pad_x = max(2, int((x1 - x0) * 0.03))
        pad_y = max(2, int((y1 - y0) * 0.06))
        x0 = clamp_int(x0 - pad_x, 0, w - 1)
        x1 = clamp_int(x1 + pad_x, x0 + 1, w)
        y0 = clamp_int(y0 - pad_y, 0, h - 1)
        y1 = clamp_int(y1 + pad_y, y0 + 1, h)

        usable_w = x1 - x0
        step = usable_w / float(digit_count)
        boxes = []
        for i in range(digit_count):
            bx0 = int(round(x0 + i * step))
            bx1 = int(round(x0 + (i + 1) * step))
            gap = max(1, int((bx1 - bx0) * 0.07))
            bx0 = clamp_int(bx0 + gap, 0, w - 1)
            bx1 = clamp_int(bx1 - gap, bx0 + 1, w)
            boxes.append((bx0, y0, bx1 - bx0, y1 - y0))
        return boxes

    @staticmethod
    def _foreground_bounds(binary: np.ndarray) -> Tuple[int, int, int, int]:
        ys, xs = np.where(binary > 0)
        if xs.size == 0 or ys.size == 0:
            return 0, 0, 0, 0
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    def _recognize_digit(
        self, digit_img: np.ndarray
    ) -> Tuple[str, float, Tuple[int, ...], Tuple[float, ...]]:
        h, w = digit_img.shape[:2]
        if h < 8 or w < 4:
            return "?", 0.0, (0, 0, 0, 0, 0, 0, 0), (0.0,) * 7

        rois = self._segment_rois(w, h)
        states = []
        ratios = []
        for sx0, sy0, sx1, sy1 in rois:
            sx0 = clamp_int(sx0, 0, w - 1)
            sx1 = clamp_int(sx1, sx0 + 1, w)
            sy0 = clamp_int(sy0, 0, h - 1)
            sy1 = clamp_int(sy1, sy0 + 1, h)
            segment = digit_img[sy0:sy1, sx0:sx1]
            ratio = cv2.countNonZero(segment) / float(segment.size)
            ratios.append(float(ratio))
            states.append(1 if ratio >= self.segment_threshold else 0)

        key = tuple(states)
        if key in DIGIT_SEGMENTS:
            confidence = self._ratio_confidence(ratios, states)
            return DIGIT_SEGMENTS[key], confidence, key, tuple(ratios)

        best_digit = "?"
        best_dist = 99
        for pattern, candidate in DIGIT_SEGMENTS.items():
            dist = sum(1 for a, b in zip(key, pattern) if a != b)
            if dist < best_dist:
                best_digit = candidate
                best_dist = dist

        if best_dist <= 1:
            confidence = max(0.45, 1.0 - best_dist / 7.0)
            return best_digit, confidence, key, tuple(ratios)
        return "?", 0.0, key, tuple(ratios)

    @staticmethod
    def _segment_rois(w: int, h: int) -> list[Tuple[int, int, int, int]]:
        return [
            (int(w * 0.22), int(h * 0.02), int(w * 0.78), int(h * 0.18)),
            (int(w * 0.03), int(h * 0.16), int(w * 0.24), int(h * 0.48)),
            (int(w * 0.76), int(h * 0.16), int(w * 0.97), int(h * 0.48)),
            (int(w * 0.22), int(h * 0.42), int(w * 0.78), int(h * 0.58)),
            (int(w * 0.03), int(h * 0.52), int(w * 0.24), int(h * 0.84)),
            (int(w * 0.76), int(h * 0.52), int(w * 0.97), int(h * 0.84)),
            (int(w * 0.22), int(h * 0.82), int(w * 0.78), int(h * 0.98)),
        ]

    def _ratio_confidence(self, ratios: list[float], states: list[int]) -> float:
        margins = []
        for ratio, state in zip(ratios, states):
            if state:
                margin = (ratio - self.segment_threshold) / max(1e-6, 1.0 - self.segment_threshold)
            else:
                margin = (self.segment_threshold - ratio) / max(1e-6, self.segment_threshold)
            margins.append(max(0.0, min(1.0, margin)))
        return float(0.55 + 0.45 * np.mean(margins))

    def _insert_decimal_points(
        self, value: str, binary: np.ndarray, boxes: list[Tuple[int, int, int, int]]
    ) -> str:
        chars = list(value)
        inserts: list[int] = []
        for i in range(len(boxes) - 1):
            x, y, w, h = boxes[i]
            nx, _, _, _ = boxes[i + 1]
            gap_x0 = min(x + w, binary.shape[1] - 1)
            gap_x1 = max(gap_x0 + 1, nx)
            dot_y0 = int(y + h * 0.70)
            dot_y1 = min(binary.shape[0], int(y + h * 0.96))
            gap = binary[dot_y0:dot_y1, gap_x0:gap_x1]
            if gap.size == 0:
                continue
            contours, _ = cv2.findContours(gap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if any(4 <= cv2.contourArea(c) <= max(80, gap.size * 0.20) for c in contours):
                inserts.append(i + 1)
        for offset, pos in enumerate(inserts):
            chars.insert(pos + offset, ".")
        return "".join(chars)

    def _annotate(
        self,
        frame: np.ndarray,
        roi: Tuple[int, int, int, int],
        value: str,
        confidence: float,
        debug_items: list[DigitDebug],
    ) -> np.ndarray:
        annotated = frame.copy()
        x, y, w, h = roi
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 210, 255), 2)
        for item in debug_items:
            bx, by, bw, bh = item.box
            color = (0, 220, 0) if item.digit != "?" else (0, 0, 255)
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, 2)
            cv2.putText(
                annotated,
                f"{item.digit} {item.confidence:.2f}",
                (bx, max(18, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            annotated,
            f"value={value} conf={confidence:.2f}",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated

    @staticmethod
    def _debug_message(debug_items: list[DigitDebug]) -> str:
        lines = []
        for idx, item in enumerate(debug_items, 1):
            states = "".join(str(v) for v in item.states)
            ratios = ",".join(f"{r:.2f}" for r in item.ratios)
            lines.append(f"d{idx}: {item.digit} conf={item.confidence:.2f} states={states} ratios=[{ratios}]")
        return "\n".join(lines)


class AutoRoiDetector:
    """Detect likely seven-segment display regions before recognition."""

    def __init__(self, digit_count: int, threshold_mode: str) -> None:
        self.digit_count = max(1, int(digit_count))
        self.threshold_mode = threshold_mode

    def detect(self, frame: np.ndarray, max_candidates: int = 5) -> list[DisplayCandidate]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        modes = self._modes_to_try()
        candidates: list[DisplayCandidate] = []
        seen: list[Tuple[int, int, int, int]] = []

        for mode in modes:
            binary = SevenSegmentRecognizer(
                digit_count=self.digit_count,
                threshold_mode=mode,
                segment_threshold=0.35,
            )._threshold(frame)
            kernel_w = max(15, int(w * 0.035))
            kernel_h = max(3, int(h * 0.012))
            join_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
            merged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, join_kernel, iterations=2)
            merged = cv2.dilate(merged, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
            contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if not self._shape_ok(x, y, bw, bh, w, h):
                    continue
                roi = self._padded_roi(x, y, bw, bh, w, h)
                if self._overlaps_seen(roi, seen):
                    continue
                seen.append(roi)
                score = self._score_roi(roi, w, h)
                candidates.append(DisplayCandidate(roi=roi, score=score, source=mode))

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[:max_candidates]

    def _modes_to_try(self) -> list[str]:
        modes = [self.threshold_mode]
        for mode in ("bright", "dark", "adaptive_bright", "adaptive_dark"):
            if mode not in modes:
                modes.append(mode)
        return modes

    def _shape_ok(self, x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> bool:
        area = w * h
        frame_area = frame_w * frame_h
        if area < frame_area * 0.001 or area > frame_area * 0.55:
            return False
        if w < frame_w * 0.04 or h < frame_h * 0.025:
            return False
        if h > frame_h * 0.70 or w > frame_w * 0.95:
            return False
        aspect = w / float(max(1, h))
        min_aspect = max(0.8, self.digit_count * 0.45)
        max_aspect = max(4.0, self.digit_count * 2.8)
        if not (min_aspect <= aspect <= max_aspect):
            return False
        if y < 2 or y + h > frame_h - 2:
            return False
        return True

    @staticmethod
    def _padded_roi(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        pad_x = max(8, int(w * 0.18))
        pad_y = max(6, int(h * 0.35))
        x0 = clamp_int(x - pad_x, 0, frame_w - 1)
        y0 = clamp_int(y - pad_y, 0, frame_h - 1)
        x1 = clamp_int(x + w + pad_x, x0 + 1, frame_w)
        y1 = clamp_int(y + h + pad_y, y0 + 1, frame_h)
        return x0, y0, x1 - x0, y1 - y0

    @staticmethod
    def _overlaps_seen(roi: Tuple[int, int, int, int], seen: list[Tuple[int, int, int, int]]) -> bool:
        x, y, w, h = roi
        area = w * h
        for sx, sy, sw, sh in seen:
            ix0 = max(x, sx)
            iy0 = max(y, sy)
            ix1 = min(x + w, sx + sw)
            iy1 = min(y + h, sy + sh)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / float(min(area, sw * sh)) > 0.55:
                return True
        return False

    @staticmethod
    def _score_roi(roi: Tuple[int, int, int, int], frame_w: int, frame_h: int) -> float:
        x, y, w, h = roi
        area_ratio = (w * h) / float(frame_w * frame_h)
        cx = x + w / 2.0
        cy = y + h / 2.0
        dx = abs(cx - frame_w / 2.0) / max(1.0, frame_w / 2.0)
        dy = abs(cy - frame_h / 2.0) / max(1.0, frame_h / 2.0)
        center_score = 1.0 - min(1.0, (dx * dx + dy * dy) ** 0.5)
        aspect = w / float(max(1, h))
        aspect_score = 1.0 / (1.0 + abs(aspect - 3.2))
        return area_ratio * 4.0 + center_score * 1.5 + aspect_score


class OllamaVisionClient:
    def __init__(self, url: str, model: str, timeout_s: float = 30.0) -> None:
        self.url = url.strip()
        self.model = model.strip()
        self.timeout_s = timeout_s

    def recognize(self, image_bgr: np.ndarray) -> Tuple[str, float, str]:
        if not self.url or not self.model:
            raise ValueError("Ollama URL and model are required")
        ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise ValueError("failed to encode image")

        payload = {
            "model": self.model,
            "prompt": (
                "识别图片中七段数码管或仪表显示的数值。只返回 JSON，格式为 "
                "{\"value\":\"123\",\"confidence\":0.92}。"
                "如果无法确定，返回 {\"value\":\"?\",\"confidence\":0}。"
                "不要输出任何解释。"
            ),
            "images": [base64.b64encode(encoded.tobytes()).decode("ascii")],
            "stream": False,
            "options": {"temperature": 0},
        }
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc

        response = json.loads(raw)
        text = str(response.get("response", "")).strip()
        parsed = self._parse_jsonish(text)
        value = str(parsed.get("value", "?")).strip()
        confidence = float(parsed.get("confidence", 0) or 0)
        return value, max(0.0, min(1.0, confidence)), text

    @staticmethod
    def _parse_jsonish(text: str) -> dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if match:
                return json.loads(match.group(0))
        raise ValueError(f"model did not return JSON: {text[:200]}")


@dataclass
class VideoStats:
    frame_count: int = 0
    drop_count: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    status: str = "Stopped"
    _times: list[float] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        size = f"{self.width}x{self.height}" if self.width else "-"
        return f"{self.status} | fps={self.fps:.1f} | frames={self.frame_count} | drops={self.drop_count} | size={size}"


class RtspCapture:
    def __init__(self, log: Callable[[str], None]) -> None:
        self._log = log
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._stats = VideoStats()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cap = None

    def start(self, url: str) -> bool:
        url = url.strip()
        if not url:
            self._log("RTSP URL is empty")
            return False
        self.stop()
        with self._lock:
            self._frame = None
            self._stats = VideoStats(status="Connecting")
        self._running = True
        self._thread = threading.Thread(target=self._loop, args=(url,), daemon=True)
        self._thread.start()
        self._log(f"RTSP connecting: {url}")
        return True

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._stats.status = "Stopped"

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def stats(self) -> VideoStats:
        with self._lock:
            return VideoStats(
                frame_count=self._stats.frame_count,
                drop_count=self._stats.drop_count,
                fps=self._stats.fps,
                width=self._stats.width,
                height=self._stats.height,
                status=self._stats.status,
            )

    def _loop(self, url: str) -> None:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self._cap = cap
        if not cap.isOpened():
            with self._lock:
                self._stats.status = "Open failed"
            self._log(f"RTSP open failed: {url}")
            self._running = False
            return
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fail_streak = 0
        with self._lock:
            self._stats.status = "Playing"
        while self._running:
            ok, frame = cap.read()
            now = time.monotonic()
            with self._lock:
                if ok and frame is not None:
                    fail_streak = 0
                    self._frame = frame
                    self._stats.frame_count += 1
                    self._stats.height, self._stats.width = frame.shape[:2]
                    self._stats._times.append(now)
                    self._stats._times = [t for t in self._stats._times if t >= now - 1.0]
                    if len(self._stats._times) >= 2:
                        span = self._stats._times[-1] - self._stats._times[0]
                        if span > 0:
                            self._stats.fps = (len(self._stats._times) - 1) / span
                else:
                    fail_streak += 1
                    self._stats.drop_count += 1
                    if fail_streak > 60:
                        self._stats.status = "Read error"
                        self._log("RTSP read error")
                        self._running = False
            if not ok or frame is None:
                time.sleep(0.04)
        try:
            cap.release()
        except Exception:
            pass
        self._cap = None
        with self._lock:
            if self._stats.status == "Playing":
                self._stats.status = "Stopped"


class RobotTts:
    def __init__(self, log: Callable[[str], None]) -> None:
        self._log = log
        self.robot = None
        self.audio = None
        self.connected = False
        self._lock = threading.Lock()

    def connect(self, local_ip: str, robot_ip: str) -> Tuple[bool, str]:
        if magicdog is None:
            return False, "magicdog_python is not importable; check PYTHONPATH and LD_LIBRARY_PATH"
        with self._lock:
            if self.connected:
                return True, "Robot already connected"
            self.robot = magicdog.MagicRobot()
            try:
                features = sdk_features_for_tts()
                if not self.robot.initialize_grpc_only(local_ip, features, robot_ip):
                    self.robot = None
                    return False, "initialize_grpc_only failed"
                status = self.robot.connect()
                if not status_ok(status):
                    msg = f"connect failed: {status.message}"
                    self.robot.shutdown()
                    self.robot = None
                    return False, msg
                self.audio = self.robot.get_audio_controller()
                try:
                    self.audio.initialize()
                except Exception as exc:
                    self._log(f"audio.initialize warning: {exc}")
                self.connected = True
                return True, "Robot TTS connected"
            except Exception as exc:
                try:
                    self.robot.shutdown()
                except Exception:
                    pass
                self.robot = None
                self.audio = None
                self.connected = False
                return False, str(exc)

    def disconnect(self) -> None:
        with self._lock:
            if self.audio:
                try:
                    self.audio.stop()
                except Exception:
                    pass
                try:
                    self.audio.shutdown()
                except Exception:
                    pass
            if self.robot:
                try:
                    self.robot.disconnect()
                    self.robot.shutdown()
                except Exception:
                    pass
            self.robot = None
            self.audio = None
            self.connected = False

    def speak(self, text: str) -> Tuple[bool, str]:
        if magicdog is None:
            return False, "magicdog_python is not importable"
        with self._lock:
            if not self.connected or not self.audio:
                return False, "Robot TTS is not connected"
            try:
                cmd = magicdog.TtsCommand()
                cmd.id = f"task2_{int(time.time() * 1000)}"
                cmd.content = text
                cmd.priority = magicdog.TtsPriority.HIGH
                cmd.mode = magicdog.TtsMode.CLEARTOP
                status = self.audio.play(cmd)
                if not status_ok(status):
                    return False, f"TTS failed: {status.message}"
                return True, "TTS sent"
            except Exception as exc:
                return False, str(exc)


class Task2MeterGui:
    def __init__(self, args: argparse.Namespace) -> None:
        self.root = tk.Tk()
        self.root.title("MagicDog Task 2 Meter Reader")
        self.root.geometry("1180x820")
        self.root.minsize(980, 680)

        self.capture_dir = Path(args.capture_dir)
        self.log_csv = Path(args.log_csv)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.log_csv.parent.mkdir(parents=True, exist_ok=True)

        self.video = RtspCapture(self.log)
        self.tts = RobotTts(self.log)
        self.current_frame: Optional[np.ndarray] = None
        self.current_result: Optional[RecognitionResult] = None
        self.loaded_image: Optional[np.ndarray] = None
        self.last_candidates: list[DisplayCandidate] = []
        self._photo = None
        self._display_scale = 1.0
        self._display_offset = (0, 0)
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect = None

        self.local_ip_var = tk.StringVar(value=args.local_ip)
        self.robot_ip_var = tk.StringVar(value=args.robot_ip)
        self.rtsp_port_var = tk.IntVar(value=args.rtsp_port)
        self.rtsp_url_var = tk.StringVar(value=f"rtsp://{args.robot_ip}:{args.rtsp_port}")
        self.digit_count_var = tk.IntVar(value=args.digits)
        self.threshold_mode_var = tk.StringVar(value=args.threshold)
        self.segment_threshold_var = tk.DoubleVar(value=args.segment_threshold)
        self.decimal_var = tk.BooleanVar(value=args.decimal)
        self.engine_var = tk.StringVar(value=args.engine)
        self.target_policy_var = tk.StringVar(value=args.target_policy)
        self.max_candidates_var = tk.IntVar(value=args.max_candidates)
        self.auto_roi_capture_var = tk.BooleanVar(value=args.auto_roi)
        self.ollama_url_var = tk.StringVar(value=args.ollama_url)
        self.ollama_model_var = tk.StringVar(value=args.ollama_model)
        self.roi_var = tk.StringVar(value=args.roi or "")
        self.point_var = tk.IntVar(value=1)
        self.auto_save_var = tk.BooleanVar(value=True)
        self.auto_speak_var = tk.BooleanVar(value=True)
        self.result_var = tk.StringVar(value="-")
        self.conf_var = tk.StringVar(value="-")
        self.status_var = tk.StringVar(value="Ready")
        self.stats_var = tk.StringVar(value=VideoStats().summary())

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, self._tick)

    def run(self) -> None:
        self.root.mainloop()

    def _build_ui(self) -> None:
        self.root.configure(bg="#f4f6f8")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("TkDefaultFont", 10))
        style.configure("Title.TLabel", font=("TkDefaultFont", 16, "bold"), background="#f4f6f8")
        style.configure("Result.TLabel", font=("TkDefaultFont", 24, "bold"), foreground="#b91c1c")

        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(outer)
        header.pack(fill=tk.X)
        ttk.Label(header, text="MagicDog Task 2 Meter Reader", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(header, textvariable=self.status_var).pack(side=tk.RIGHT)

        conn = ttk.LabelFrame(outer, text="Connection")
        conn.pack(fill=tk.X, pady=(8, 6))
        ttk.Label(conn, text="Local IP").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Entry(conn, textvariable=self.local_ip_var, width=16).grid(row=0, column=1, padx=5, pady=5)
        ttk.Label(conn, text="Robot IP").grid(row=0, column=2, padx=5, pady=5, sticky=tk.W)
        ttk.Entry(conn, textvariable=self.robot_ip_var, width=16).grid(row=0, column=3, padx=5, pady=5)
        ttk.Label(conn, text="RTSP").grid(row=0, column=4, padx=5, pady=5, sticky=tk.W)
        ttk.Entry(conn, textvariable=self.rtsp_url_var, width=36).grid(row=0, column=5, padx=5, pady=5, sticky=tk.EW)
        ttk.Button(conn, text="Sync URL", command=self.sync_rtsp_url).grid(row=0, column=6, padx=4)
        ttk.Button(conn, text="Connect TTS", command=self.connect_tts).grid(row=0, column=7, padx=4)
        ttk.Button(conn, text="Start Video", command=self.start_video).grid(row=0, column=8, padx=4)
        ttk.Button(conn, text="Stop Video", command=self.stop_video).grid(row=0, column=9, padx=4)
        conn.columnconfigure(5, weight=1)

        body = ttk.Frame(outer)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(left, bg="#101820", highlightthickness=1, highlightbackground="#94a3b8")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.create_text(20, 20, anchor=tk.NW, fill="#cbd5e1", text="Start RTSP or load an image")
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        ttk.Label(left, textvariable=self.stats_var).grid(row=1, column=0, sticky=tk.W, pady=(4, 0))

        right = ttk.Frame(body, width=330)
        right.grid(row=0, column=1, sticky="ns")
        right.columnconfigure(0, weight=1)

        result_box = ttk.LabelFrame(right, text="Result")
        result_box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(result_box, textvariable=self.result_var, style="Result.TLabel").pack(anchor=tk.W, padx=8, pady=(4, 0))
        ttk.Label(result_box, textvariable=self.conf_var).pack(anchor=tk.W, padx=8, pady=(0, 6))

        controls = ttk.LabelFrame(right, text="Recognition")
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self._grid_labeled(controls, 0, "Digits", ttk.Spinbox(controls, from_=1, to=8, textvariable=self.digit_count_var, width=8))
        self._grid_labeled(
            controls,
            1,
            "Engine",
            ttk.Combobox(
                controls,
                textvariable=self.engine_var,
                values=("opencv", "ollama"),
                state="readonly",
                width=18,
            ),
        )
        self._grid_labeled(
            controls,
            2,
            "Threshold",
            ttk.Combobox(
                controls,
                textvariable=self.threshold_mode_var,
                values=("bright", "dark", "adaptive_bright", "adaptive_dark"),
                state="readonly",
                width=18,
            ),
        )
        self._grid_labeled(
            controls,
            3,
            "Segment min",
            ttk.Scale(
                controls,
                variable=self.segment_threshold_var,
                from_=0.15,
                to=0.65,
                orient=tk.HORIZONTAL,
            ),
        )
        ttk.Checkbutton(controls, text="Detect decimal point", variable=self.decimal_var).grid(
            row=4, column=0, columnspan=2, sticky=tk.W, padx=8, pady=4
        )
        ttk.Checkbutton(controls, text="Auto ROI on Capture", variable=self.auto_roi_capture_var).grid(
            row=5, column=0, columnspan=2, sticky=tk.W, padx=8, pady=4
        )
        self._grid_labeled(
            controls,
            6,
            "Target",
            ttk.Combobox(
                controls,
                textvariable=self.target_policy_var,
                values=("center", "largest", "highest_conf", "left_to_right"),
                state="readonly",
                width=18,
            ),
        )
        self._grid_labeled(
            controls,
            7,
            "Max displays",
            ttk.Spinbox(controls, from_=1, to=8, textvariable=self.max_candidates_var, width=8),
        )
        ttk.Label(controls, text="ROI x,y,w,h").grid(row=8, column=0, sticky=tk.W, padx=8, pady=4)
        ttk.Entry(controls, textvariable=self.roi_var, width=24).grid(row=8, column=1, sticky="ew", padx=8, pady=4)
        btns = ttk.Frame(controls)
        btns.grid(row=9, column=0, columnspan=2, sticky="ew", padx=8, pady=4)
        ttk.Button(btns, text="Full ROI", command=self.set_full_roi).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btns, text="Auto ROI", command=self.auto_roi_now).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Recognize", command=self.recognize_now).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Load Image", command=self.load_image).pack(side=tk.LEFT, padx=4)
        model_row = ttk.Frame(controls)
        model_row.grid(row=10, column=0, columnspan=2, sticky="ew", padx=8, pady=(2, 4))
        ttk.Label(model_row, text="Ollama").pack(side=tk.LEFT)
        ttk.Entry(model_row, textvariable=self.ollama_model_var, width=12).pack(side=tk.LEFT, padx=(6, 4))
        ttk.Entry(model_row, textvariable=self.ollama_url_var, width=26).pack(side=tk.LEFT, padx=4)
        controls.columnconfigure(1, weight=1)

        capture = ttk.LabelFrame(right, text="Capture")
        capture.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self._grid_labeled(capture, 0, "Point", ttk.Spinbox(capture, from_=1, to=20, textvariable=self.point_var, width=8))
        ttk.Checkbutton(capture, text="Save images + CSV", variable=self.auto_save_var).grid(
            row=1, column=0, columnspan=2, sticky=tk.W, padx=8, pady=4
        )
        ttk.Checkbutton(capture, text="Speak after capture", variable=self.auto_speak_var).grid(
            row=2, column=0, columnspan=2, sticky=tk.W, padx=8, pady=4
        )
        row = ttk.Frame(capture)
        row.grid(row=3, column=0, columnspan=2, sticky="ew", padx=8, pady=6)
        ttk.Button(row, text="Capture Point", command=self.capture_point).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(row, text="Speak Result", command=self.speak_result).pack(side=tk.LEFT, padx=4)

        debug = ttk.LabelFrame(right, text="Digit Debug")
        debug.grid(row=3, column=0, sticky="nsew")
        right.rowconfigure(3, weight=1)
        self.debug_text = tk.Text(debug, height=12, width=42, wrap=tk.NONE)
        self.debug_text.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        log_box = ttk.LabelFrame(outer, text="Log")
        log_box.pack(fill=tk.X, pady=(8, 0))
        self.log_text = tk.Text(log_box, height=5, wrap=tk.WORD)
        self.log_text.pack(fill=tk.X, padx=6, pady=6)

    @staticmethod
    def _grid_labeled(parent: ttk.Frame, row: int, label: str, widget: tk.Widget) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, padx=8, pady=4)
        widget.grid(row=row, column=1, sticky="ew", padx=8, pady=4)

    def log(self, msg: str) -> None:
        logging.info(msg)
        def append() -> None:
            self.log_text.insert(tk.END, f"{datetime.now().strftime('%H:%M:%S')} {msg}\n")
            self.log_text.see(tk.END)
            self.status_var.set(msg)
        if hasattr(self, "log_text"):
            self.root.after(0, append)

    def sync_rtsp_url(self) -> None:
        self.rtsp_url_var.set(f"rtsp://{self.robot_ip_var.get().strip()}:{self.rtsp_port_var.get()}")

    def connect_tts(self) -> None:
        self.status_var.set("Connecting TTS...")
        def worker() -> None:
            ok, msg = self.tts.connect(self.local_ip_var.get().strip(), self.robot_ip_var.get().strip())
            self.log(msg if ok else f"TTS connect failed: {msg}")
        threading.Thread(target=worker, daemon=True).start()

    def start_video(self) -> None:
        self.loaded_image = None
        self.video.start(self.rtsp_url_var.get())

    def stop_video(self) -> None:
        self.video.stop()
        self.log("Video stopped")

    def load_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Load meter image",
            filetypes=(("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")),
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Load failed", f"Cannot read image: {path}")
            return
        self.video.stop()
        self.loaded_image = img
        self.current_frame = img.copy()
        self.log(f"Loaded image: {path}")
        self.recognize_now()

    def set_full_roi(self) -> None:
        frame = self._get_source_frame()
        if frame is None:
            self.roi_var.set("")
            return
        h, w = frame.shape[:2]
        self.roi_var.set(f"0,0,{w},{h}")
        self.recognize_now()

    def _get_source_frame(self) -> Optional[np.ndarray]:
        if self.loaded_image is not None:
            return self.loaded_image.copy()
        frame = self.video.latest()
        if frame is not None:
            return frame
        return self.current_frame.copy() if self.current_frame is not None else None

    def _make_recognizer(self) -> SevenSegmentRecognizer:
        return SevenSegmentRecognizer(
            digit_count=self.digit_count_var.get(),
            threshold_mode=self.threshold_mode_var.get(),
            segment_threshold=self.segment_threshold_var.get(),
            detect_decimal=self.decimal_var.get(),
        )

    def _make_detector(self) -> AutoRoiDetector:
        return AutoRoiDetector(
            digit_count=self.digit_count_var.get(),
            threshold_mode=self.threshold_mode_var.get(),
        )

    def recognize_now(self) -> Optional[RecognitionResult]:
        frame = self._get_source_frame()
        if frame is None:
            self.log("No frame available")
            return None
        if self.auto_roi_capture_var.get() and not self.roi_var.get().strip():
            return self.recognize_auto(frame)
        try:
            roi = parse_roi(self.roi_var.get())
            result = self._recognize_roi(frame, roi)
        except Exception as exc:
            self.log(f"Recognition failed: {exc}")
            return None

        self.current_frame = frame.copy()
        self.current_result = result
        self.result_var.set(result.value)
        self.conf_var.set(f"confidence: {result.confidence:.2f}")
        self._set_debug_text(result.message)
        self._draw_frame(result.annotated)
        return result

    def auto_roi_now(self) -> Optional[RecognitionResult]:
        frame = self._get_source_frame()
        if frame is None:
            self.log("No frame available")
            return None
        return self.recognize_auto(frame)

    def recognize_auto(self, frame: Optional[np.ndarray] = None) -> Optional[RecognitionResult]:
        frame = frame if frame is not None else self._get_source_frame()
        if frame is None:
            self.log("No frame available")
            return None
        try:
            candidates = self._make_detector().detect(frame, self.max_candidates_var.get())
            if not candidates:
                self.log("Auto ROI found no display candidates")
                self._draw_frame(frame)
                return None
            result = self._recognize_candidates(frame, candidates)
        except Exception as exc:
            self.log(f"Auto recognition failed: {exc}")
            return None

        self.current_frame = frame.copy()
        self.current_result = result
        self.result_var.set(result.value)
        self.conf_var.set(f"confidence: {result.confidence:.2f}")
        self._set_debug_text(result.message)
        self._draw_frame(result.annotated)
        if result.roi:
            x, y, w, h = result.roi
            self.roi_var.set(f"{x},{y},{w},{h}")
        self.log(f"Auto result: {result.value}")
        return result

    def _recognize_roi(self, frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> RecognitionResult:
        if self.engine_var.get() == "ollama":
            if roi is None:
                roi = (0, 0, frame.shape[1], frame.shape[0])
            return self._recognize_roi_ollama(frame, roi)
        return self._make_recognizer().recognize(frame, roi)

    def _recognize_roi_ollama(self, frame: np.ndarray, roi: Tuple[int, int, int, int]) -> RecognitionResult:
        roi = clamp_roi(roi, frame)
        cropped = crop_roi(frame, roi)
        client = OllamaVisionClient(self.ollama_url_var.get(), self.ollama_model_var.get())
        value, confidence, raw = client.recognize(cropped)
        annotated = frame.copy()
        x, y, w, h = roi
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 160, 0), 2)
        cv2.putText(
            annotated,
            f"value={value} conf={confidence:.2f}",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        msg = f"ollama model={self.ollama_model_var.get()}\nroi={roi}\nraw={raw}"
        return RecognitionResult(value=value, confidence=confidence, annotated=annotated, binary_roi=gray, roi=roi, message=msg)

    def _recognize_candidates(self, frame: np.ndarray, candidates: list[DisplayCandidate]) -> RecognitionResult:
        policy = self.target_policy_var.get()
        ordered = self._order_candidates(frame, candidates, policy)
        if policy == "left_to_right":
            selected = ordered[: max(1, self.max_candidates_var.get())]
        else:
            selected = ordered[:1]

        for candidate in selected:
            candidate.result = self._recognize_roi(frame, candidate.roi)

        if policy == "highest_conf" and len(candidates) > 1:
            for candidate in candidates:
                if candidate.result is None:
                    candidate.result = self._recognize_roi(frame, candidate.roi)
            selected = sorted(candidates, key=lambda c: c.result.confidence if c.result else 0.0, reverse=True)[:1]

        self.last_candidates = candidates
        if policy != "left_to_right":
            result = selected[0].result
            if result is None:
                raise RuntimeError("candidate recognition produced no result")
            result.annotated = self._annotate_candidates(frame, candidates, selected)
            result.message = self._candidate_debug(candidates)
            return result

        values = []
        confs = []
        for candidate in selected:
            if candidate.result:
                values.append(candidate.result.value)
                confs.append(candidate.result.confidence)
        combined = ",".join(values) if values else "?"
        confidence = float(np.mean(confs)) if confs else 0.0
        annotated = self._annotate_candidates(frame, candidates, selected)
        first_binary = selected[0].result.binary_roi if selected and selected[0].result else np.zeros((1, 1), dtype=np.uint8)
        first_roi = selected[0].roi if selected else None
        return RecognitionResult(
            value=combined,
            confidence=confidence,
            annotated=annotated,
            binary_roi=first_binary,
            roi=first_roi,
            message=self._candidate_debug(candidates),
        )

    def _order_candidates(
        self,
        frame: np.ndarray,
        candidates: list[DisplayCandidate],
        policy: str,
    ) -> list[DisplayCandidate]:
        h, w = frame.shape[:2]
        if policy == "left_to_right":
            return sorted(candidates, key=lambda c: c.roi[0])
        if policy == "largest":
            return sorted(candidates, key=lambda c: c.area, reverse=True)
        if policy == "highest_conf":
            return sorted(candidates, key=lambda c: c.score, reverse=True)
        cx0, cy0 = w / 2.0, h / 2.0
        return sorted(
            candidates,
            key=lambda c: ((c.center[0] - cx0) ** 2 + (c.center[1] - cy0) ** 2) ** 0.5,
        )

    def _annotate_candidates(
        self,
        frame: np.ndarray,
        candidates: list[DisplayCandidate],
        selected: list[DisplayCandidate],
    ) -> np.ndarray:
        annotated = frame.copy()
        selected_ids = {id(c) for c in selected}
        for idx, candidate in enumerate(candidates, 1):
            x, y, w, h = candidate.roi
            is_selected = id(candidate) in selected_ids
            color = (0, 220, 0) if is_selected else (255, 160, 0)
            width = 3 if is_selected else 1
            label = f"#{idx}"
            if candidate.result:
                label += f" {candidate.result.value} {candidate.result.confidence:.2f}"
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, width)
            cv2.putText(
                annotated,
                label,
                (x, max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        if selected and selected[0].result:
            cv2.putText(
                annotated,
                f"value={','.join(c.result.value for c in selected if c.result)}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def _candidate_debug(candidates: list[DisplayCandidate]) -> str:
        lines = []
        for idx, candidate in enumerate(candidates, 1):
            result = candidate.result
            value = result.value if result else "-"
            conf = result.confidence if result else 0.0
            lines.append(
                f"#{idx}: roi={candidate.roi} score={candidate.score:.3f} "
                f"source={candidate.source} value={value} conf={conf:.2f}"
            )
            if result and result.message:
                lines.append(result.message)
        return "\n".join(lines)

    def capture_point(self) -> None:
        if self.auto_roi_capture_var.get():
            result = self.auto_roi_now()
        else:
            result = self.recognize_now()
        if result is None:
            return
        point = self.point_var.get()
        if self.auto_save_var.get():
            self._save_capture(point, result)
        if self.auto_speak_var.get():
            self.speak_result()
        self.point_var.set(point + 1)

    def _save_capture(self, point: int, result: RecognitionResult) -> None:
        if self.current_frame is None:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_path = self.capture_dir / f"point_{point}_{ts}_raw.jpg"
        result_path = self.capture_dir / f"point_{point}_{ts}_result.jpg"
        binary_path = self.capture_dir / f"point_{point}_{ts}_binary.jpg"
        cv2.imwrite(str(raw_path), self.current_frame)
        cv2.imwrite(str(result_path), result.annotated)
        cv2.imwrite(str(binary_path), result.binary_roi)
        exists = self.log_csv.exists()
        with self.log_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(
                    [
                        "point",
                        "timestamp",
                        "value",
                        "confidence",
                        "roi",
                        "engine",
                        "target_policy",
                        "threshold",
                        "segment_threshold",
                        "raw_image",
                        "result_image",
                        "binary_image",
                    ]
                )
            writer.writerow(
                [
                    point,
                    ts,
                    result.value,
                    f"{result.confidence:.3f}",
                    self.roi_var.get(),
                    self.engine_var.get(),
                    self.target_policy_var.get(),
                    self.threshold_mode_var.get(),
                    f"{self.segment_threshold_var.get():.3f}",
                    raw_path,
                    result_path,
                    binary_path,
                ]
            )
        self.log(f"Saved point {point}: value={result.value}")

    def speak_result(self) -> None:
        value = self.result_var.get().strip()
        if not value or value == "-":
            self.log("No recognized value to speak")
            return
        point = self.point_var.get()
        text = f"{point}号仪表数值为{value}"
        def worker() -> None:
            ok, msg = self.tts.speak(text)
            self.log(msg if ok else f"TTS failed: {msg}")
        threading.Thread(target=worker, daemon=True).start()

    def _set_debug_text(self, text: str) -> None:
        self.debug_text.delete("1.0", tk.END)
        self.debug_text.insert("1.0", text)

    def _tick(self) -> None:
        stats = self.video.stats()
        self.stats_var.set(stats.summary())
        if self.loaded_image is None:
            frame = self.video.latest()
            if frame is not None:
                self.current_frame = frame
                if (
                    self.current_result is not None
                    and self.engine_var.get() == "opencv"
                    and self.roi_var.get().strip()
                    and not self.auto_roi_capture_var.get()
                ):
                    try:
                        roi = parse_roi(self.roi_var.get())
                        result = self._make_recognizer().recognize(frame, roi)
                        self.current_result = result
                        self.result_var.set(result.value)
                        self.conf_var.set(f"confidence: {result.confidence:.2f}")
                        self._set_debug_text(result.message)
                        self._draw_frame(result.annotated)
                    except Exception:
                        self._draw_frame(frame)
                else:
                    self._draw_frame(frame)
        self.root.after(100, self._tick)

    def _draw_frame(self, frame: np.ndarray) -> None:
        canvas_w = max(100, self.canvas.winfo_width())
        canvas_h = max(100, self.canvas.winfo_height())
        src_h, src_w = frame.shape[:2]
        scale = min(canvas_w / src_w, canvas_h / src_h)
        disp_w = max(1, int(src_w * scale))
        disp_h = max(1, int(src_h * scale))
        off_x = (canvas_w - disp_w) // 2
        off_y = (canvas_h - disp_h) // 2
        resized = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("frame")
        self.canvas.create_image(off_x, off_y, image=self._photo, anchor=tk.NW, tags="frame")
        self.canvas.tag_lower("frame")
        self._display_scale = scale
        self._display_offset = (off_x, off_y)
        self._draw_roi_overlay()

    def _draw_roi_overlay(self) -> None:
        self.canvas.delete("roi")
        try:
            roi = parse_roi(self.roi_var.get())
        except Exception:
            return
        if not roi:
            return
        x, y, w, h = roi
        ox, oy = self._display_offset
        s = self._display_scale
        self.canvas.create_rectangle(
            ox + x * s,
            oy + y * s,
            ox + (x + w) * s,
            oy + (y + h) * s,
            outline="#facc15",
            width=2,
            tags="roi",
        )

    def _canvas_to_image(self, cx: int, cy: int) -> Optional[Tuple[int, int]]:
        frame = self._get_source_frame()
        if frame is None:
            return None
        src_h, src_w = frame.shape[:2]
        ox, oy = self._display_offset
        s = self._display_scale
        ix = int((cx - ox) / s)
        iy = int((cy - oy) / s)
        if ix < 0 or iy < 0 or ix >= src_w or iy >= src_h:
            return None
        return ix, iy

    def _on_mouse_down(self, event) -> None:
        point = self._canvas_to_image(event.x, event.y)
        if point is None:
            return
        self._drag_start = point

    def _on_mouse_drag(self, event) -> None:
        if self._drag_start is None:
            return
        point = self._canvas_to_image(event.x, event.y)
        if point is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = point
        x = min(x0, x1)
        y = min(y0, y1)
        w = abs(x1 - x0)
        h = abs(y1 - y0)
        self.roi_var.set(f"{x},{y},{w},{h}")
        self._draw_roi_overlay()

    def _on_mouse_up(self, event) -> None:
        if self._drag_start is None:
            return
        self._drag_start = None
        try:
            roi = parse_roi(self.roi_var.get())
            if roi and roi[2] >= 10 and roi[3] >= 10:
                self.recognize_now()
        except Exception:
            pass

    def close(self) -> None:
        self.video.stop()
        self.tts.disconnect()
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="MagicDog Task 2 meter reader GUI")
    parser.add_argument("--local-ip", default="192.168.55.10")
    parser.add_argument("--robot-ip", default="192.168.55.200")
    parser.add_argument("--rtsp-port", type=int, default=8082)
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--roi", default="")
    parser.add_argument(
        "--threshold",
        default="bright",
        choices=("bright", "dark", "adaptive_bright", "adaptive_dark"),
    )
    parser.add_argument("--segment-threshold", type=float, default=0.35)
    parser.add_argument("--decimal", action="store_true")
    parser.add_argument("--engine", default="opencv", choices=("opencv", "ollama"))
    parser.add_argument(
        "--target-policy",
        default="center",
        choices=("center", "largest", "highest_conf", "left_to_right"),
    )
    parser.add_argument("--max-candidates", type=int, default=3)
    parser.add_argument("--auto-roi", dest="auto_roi", action="store_true", default=True)
    parser.add_argument("--manual-roi", dest="auto_roi", action="store_false")
    parser.add_argument("--ollama-model", default="qwen2.5vl:3b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate")
    parser.add_argument("--capture-dir", default=str(SDK_ROOT / "competition" / "task2" / "captures"))
    parser.add_argument("--log-csv", default=str(SDK_ROOT / "competition" / "task2" / "logs" / "task2_results.csv"))
    args = parser.parse_args()

    app = Task2MeterGui(args)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
