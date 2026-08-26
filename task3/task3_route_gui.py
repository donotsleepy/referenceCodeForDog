#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task3 route GUI based on magicdog_sdk-latest/example/python/viz_nav/viz_nav.py.

This GUI is for building a map, placing inspection points on the map, assigning
actions to each point, and saving a route JSON that task3_recorder_executor.py
can execute automatically.

The robot session, map handling, localization/nav polling, and joystick stream
follow the latest viz_nav.py implementation.  The multi-point route editor and
per-point actions remain Task3-specific extensions.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional

import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
LATEST_SDK_ROOT = WORKSPACE_ROOT / "magicdog_sdk-latest"
LATEST_VIZ_NAV_FILE = LATEST_SDK_ROOT / "example" / "python" / "viz_nav" / "viz_nav.py"
LATEST_VIZ_NAV_DIR = LATEST_VIZ_NAV_FILE.parent


def _latest_sdk_runtime_dirs() -> list[Path]:
    """Return latest-SDK Python/native-library directories for this machine."""
    machine = platform.machine().lower()
    arch_names = [machine]
    if machine in {"amd64", "x64"}:
        arch_names.append("x86_64")
    elif machine in {"arm64", "armv8l"}:
        arch_names.append("aarch64")
    candidates = [LATEST_SDK_ROOT / "build"]
    candidates.extend(LATEST_SDK_ROOT / "lib" / arch for arch in arch_names)
    result: list[Path] = []
    for path in candidates:
        if path.is_dir() and path not in result:
            result.append(path)
    return result


def _prepare_latest_sdk_import_path() -> None:
    """Prefer magicdog_sdk-latest over an older SDK already present in PYTHONPATH."""
    for path in reversed(_latest_sdk_runtime_dirs()):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)
    viz_dir = str(LATEST_VIZ_NAV_DIR)
    if viz_dir not in sys.path:
        sys.path.insert(0, viz_dir)


try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyArrow
except Exception as exc:
    tk = None
    ttk = None
    filedialog = None
    messagebox = None
    FigureCanvasTkAgg = None
    Figure = None
    FancyArrow = None
    _GUI_IMPORT_ERROR = exc
else:
    _GUI_IMPORT_ERROR = None

try:
    import cv2
    from PIL import Image, ImageTk
except Exception as exc:
    cv2 = None
    Image = None
    ImageTk = None
    _VIDEO_IMPORT_ERROR = exc
else:
    _VIDEO_IMPORT_ERROR = None

_prepare_latest_sdk_import_path()

from task3_recorder_executor import (
    TASK3_ROOT,
    RtspFrameSource,
    route_points_to_steps,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


_LATEST_VIZ_NAV_MODULE: Optional[ModuleType] = None


def _load_latest_viz_nav() -> ModuleType:
    """Load the latest reference module lazily so --no-robot remains usable."""
    global _LATEST_VIZ_NAV_MODULE
    if _LATEST_VIZ_NAV_MODULE is not None:
        return _LATEST_VIZ_NAV_MODULE
    if not LATEST_VIZ_NAV_FILE.is_file():
        raise RuntimeError(f"Latest viz_nav.py not found: {LATEST_VIZ_NAV_FILE}")
    _prepare_latest_sdk_import_path()
    spec = importlib.util.spec_from_file_location("magicdog_latest_viz_nav", LATEST_VIZ_NAV_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load latest viz_nav.py: {LATEST_VIZ_NAV_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except SystemExit as exc:
        sys.modules.pop(spec.name, None)
        raise RuntimeError(str(exc)) from exc
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    _LATEST_VIZ_NAV_MODULE = module
    return module


class LatestVizNavTask3:
    """Task3 adapter around the latest viz_nav.py RobotSession.

    Only the small API used by this route editor is exposed.  SDK connection,
    background localization/nav polling, map raster conversion, and the 20 Hz
    joystick stream are delegated to the latest reference implementation.
    """

    def __init__(self, local_ip: str, robot_ip: str, no_robot: bool = False) -> None:
        self.local_ip = local_ip
        self.robot_ip = robot_ip
        self.no_robot = no_robot
        self.viz: Optional[ModuleType] = None
        self.session = None
        self.connected = False
        self.joystick_streaming = False
        self.connection_message = ""

    def _require_session(self):
        if self.no_robot:
            return None
        if not self.session or not self.connected:
            raise RuntimeError("Connect first")
        return self.session

    def _require_ok(self, status: Any, label: str) -> None:
        if self.no_robot:
            return
        if self.viz is None or not self.viz._status_ok(status):
            code = getattr(status, "code", "?")
            message = getattr(status, "message", "")
            raise RuntimeError(f"{label} failed: code={code} message={message}")

    def connect(self) -> None:
        if self.no_robot:
            self.connected = True
            self.connection_message = "Connected (--no-robot, latest viz_nav workflow)"
            return
        self.viz = _load_latest_viz_nav()
        self.session = self.viz.RobotSession()
        ok, message = self.session.connect(self.local_ip, self.robot_ip)
        if not ok:
            self.session = None
            raise RuntimeError(message)
        self.connected = True
        self.connection_message = message

    def disconnect(self) -> None:
        if self.session is not None:
            self.session.disconnect()
        self.session = None
        self.connected = False
        self.joystick_streaming = False

    def set_nav_gait(self) -> None:
        if self.no_robot:
            return
        session = self._require_session()
        ok, message = session.set_gait(self.viz.magicdog.GaitMode.GAIT_DOWN_CLIMB_STAIRS)
        if not ok:
            raise RuntimeError(f"set nav gait failed: {message}")

    def recovery_stand(self, settle_s: float = 3.0) -> None:
        if self.no_robot:
            return
        session = self._require_session()
        ok, message = session.execute_trick(self.viz.magicdog.TrickAction.ACTION_RECOVERY_STAND)
        if not ok:
            raise RuntimeError(f"recovery stand failed: {message}")
        time.sleep(max(0.0, settle_s))
        ok, message = session.set_gait(self.viz.magicdog.GaitMode.GAIT_STAND_R)
        if not ok:
            raise RuntimeError(f"set stand gait failed: {message}")

    def prepare_manual_drive(self) -> None:
        self.set_nav_gait()

    def start_joystick_stream(
        self, get_axes: Callable[[], tuple[float, float, float, float]]
    ) -> None:
        if self.no_robot:
            self.joystick_streaming = True
            return
        session = self._require_session()
        status = session.high.enable_joy_stick()
        message = str(getattr(status, "message", ""))
        if not self.viz._status_ok(status) and "already enabled" not in message.lower():
            self._require_ok(status, "enable_joy_stick")
        session.start_joy_loop(get_axes)
        self.joystick_streaming = True

    def stop_joystick_stream(self, send_zero: bool = True) -> None:
        if self.no_robot:
            self.joystick_streaming = False
            return
        session = self._require_session()
        if send_zero and session.high is not None:
            command = self.viz.magicdog.JoystickCommand()
            command.left_x_axis = 0.0
            command.left_y_axis = 0.0
            command.right_x_axis = 0.0
            command.right_y_axis = 0.0
            try:
                session.high.send_joystick_command(command)
            except Exception:
                pass
        session._stop_joy()
        self.joystick_streaming = False

    def start_mapping(self) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.start_mapping()
        self._require_ok(status, "start_mapping")

    def cancel_mapping(self) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.cancel_mapping()
        self._require_ok(status, "cancel_mapping")

    def save_map(self, name: str) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.save_map(name)
        self._require_ok(status, "save_map")

    def get_map_infos(self) -> tuple[str, list[Any]]:
        if self.no_robot:
            return "", []
        status, info = self._require_session().slam.get_all_map_info()
        self._require_ok(status, "get_all_map_info")
        return str(info.current_map_name), list(info.map_infos)

    def get_map_raster(
        self, map_info: Any
    ) -> tuple[Optional[np.ndarray], tuple[float, float], float, str]:
        if self.no_robot:
            return None, (0.0, 0.0), 0.05, ""
        meta = map_info.map_meta_data
        array = self.viz._image_bytes_to_array(meta.map_image_data)
        origin = (float(meta.origin.position[0]), float(meta.origin.position[1]))
        resolution = float(meta.resolution) if float(meta.resolution) > 0 else 0.05
        return array, origin, resolution, str(map_info.map_name)

    def load_map(self, name: str) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.load_map(name)
        message = str(getattr(status, "message", ""))
        if self.viz._status_ok(status):
            return
        if "已经是默认地图" in message or "already" in message.lower():
            logging.info("load_map skipped: %s", message)
            return
        self._require_ok(status, "load_map")

    def delete_map(self, name: str) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.delete_map(name)
        self._require_ok(status, "delete_map")

    def switch_location(self) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.switch_to_location()
        self._require_ok(status, "switch_to_location")

    def switch_idle(self) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.switch_to_idle()
        self._require_ok(status, "switch_to_idle")

    def activate_navigation(self) -> None:
        if self.no_robot:
            return
        status = self._require_session().slam.activate_nav_mode(self.viz.magicdog.NavMode.GRID_MAP)
        self._require_ok(status, "activate_nav_mode")

    def get_pose(self) -> Optional[tuple[float, float, float]]:
        if self.no_robot:
            return (0.0, 0.0, 0.0)
        session = self._require_session()
        with session._lock:
            localization = session.localization
        if localization is None:
            return None
        if hasattr(localization, "is_localization") and not localization.is_localization:
            return None
        pose = localization.pose
        return (
            float(pose.position[0]),
            float(pose.position[1]),
            float(pose.orientation[2]),
        )

    def get_nav_status_text(self) -> str:
        if self.no_robot:
            return "no-robot"
        session = self._require_session()
        with session._lock:
            return session.nav_status_msg or "—"


class Task3RouteGui:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = tk.Tk()
        self.root.title("MagicDog Task3 Route GUI")
        self.root.geometry("1320x840")

        self.dog: Optional[LatestVizNavTask3] = None
        self.connected = False
        self.map_infos: list[Any] = []
        self.map_array: Optional[np.ndarray] = None
        self.map_origin = (0.0, 0.0)
        self.map_resolution = 0.05
        self.current_map_name = ""
        self.localization_pose: Optional[tuple[float, float, float]] = None
        self.init_pose: Optional[tuple[float, float, float]] = None
        self.nav_status_text = "—"
        self.route_points: list[dict[str, Any]] = []
        self.selected_index: Optional[int] = None
        self._rotate_active = False
        self._rotate_target = "point"
        self.mapping_active = False
        self._joy_axes = (0.0, 0.0, 0.0, 0.0)
        self._joy_running = False
        self._video_running = False
        self._video_thread: Optional[threading.Thread] = None
        self._video_source: Optional[RtspFrameSource] = None
        self._video_lock = threading.Lock()
        self._video_frame: Optional[np.ndarray] = None
        self._video_photo = None
        self._drive_prepared = False

        self.local_ip_var = tk.StringVar(value=args.local_ip)
        self.robot_ip_var = tk.StringVar(value=args.robot_ip)
        self.rtsp_port_var = tk.IntVar(value=args.rtsp_port)
        self.rtsp_url_var = tk.StringVar(value=self._default_rtsp_url())
        self.route_path_var = tk.StringVar(value=str(TASK3_ROOT / "scripts" / "task3_gui_route.json"))
        self.save_map_name_var = tk.StringVar(value="task3_map")
        self.status_var = tk.StringVar(value="Disconnected")
        self.video_status_var = tk.StringVar(value="Camera: stopped")
        self.map_click_mode_var = tk.StringVar(value="point")
        self.drive_speed_var = tk.DoubleVar(value=0.45)
        self.turn_speed_var = tk.DoubleVar(value=0.40)

        self.point_name_var = tk.StringVar(value="")
        self.point_x_var = tk.DoubleVar(value=0.0)
        self.point_y_var = tk.DoubleVar(value=0.0)
        self.point_yaw_var = tk.DoubleVar(value=0.0)
        self.point_timeout_var = tk.DoubleVar(value=40.0)
        self.point_wait_var = tk.DoubleVar(value=0.5)

        self.action_type_var = tk.StringVar(value="capture_meter")
        self.action_roi_var = tk.StringVar(value="")
        self.action_speech_var = tk.StringVar(value="当前仪表数值为{value}")
        self.action_head_pitch_var = tk.DoubleVar(value=-0.2)
        self.action_retries_var = tk.IntVar(value=2)
        self.action_min_conf_var = tk.DoubleVar(value=0.55)
        self.action_leak_color_var = tk.StringVar(value="auto")
        self.action_leak_ratio_var = tk.DoubleVar(value=0.03)
        self.vlm_provider_var = tk.StringVar(value=args.vlm_provider)
        self.model_var = tk.StringVar(value=args.model)
        self.qwen_url_var = tk.StringVar(value=args.qwen_url)
        self.qwen_api_key_var = tk.StringVar(value=args.qwen_api_key)
        self.no_proxy_var = tk.BooleanVar(value=args.no_proxy)

        self._build_ui()
        self._schedule_poll()
        self._schedule_redraw()
        self._schedule_live_map_refresh()
        self._schedule_video_frame()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _default_rtsp_url(self) -> str:
        return f"rtsp://{self.robot_ip_var.get().strip()}:{self.rtsp_port_var.get()}"

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        self._build_top_bar()
        self.notebook = ttk.Notebook(self.root)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.mapping_tab = ttk.Frame(self.notebook)
        self.route_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.mapping_tab, text="Mapping")
        self.notebook.add(self.route_tab, text="Route Setup")
        self._build_mapping_page()
        self._build_route_page()
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)

    def _build_top_bar(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.grid(row=0, column=0, sticky="ew")
        for label, var, width in (
            ("Local IP", self.local_ip_var, 15),
            ("Robot IP", self.robot_ip_var, 15),
            ("RTSP Port", self.rtsp_port_var, 8),
        ):
            ttk.Label(top, text=label).pack(side=tk.LEFT, padx=(0, 4))
            ttk.Entry(top, textvariable=var, width=width).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(top, text="Connect", command=self._connect).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Disconnect", command=self._disconnect).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.LEFT, padx=12)

    def _build_mapping_page(self) -> None:
        self.mapping_tab.columnconfigure(0, weight=0)
        self.mapping_tab.columnconfigure(1, weight=1)
        self.mapping_tab.columnconfigure(2, weight=1)
        self.mapping_tab.rowconfigure(0, weight=1)
        self._build_left_panel(self.mapping_tab)
        self._build_mapping_map_panel(self.mapping_tab)
        self._build_camera_panel(self.mapping_tab)

    def _build_route_page(self) -> None:
        self.route_tab.columnconfigure(0, weight=0)
        self.route_tab.columnconfigure(1, weight=1)
        self.route_tab.columnconfigure(2, weight=0)
        self.route_tab.rowconfigure(0, weight=1)
        self._build_route_tools_panel(self.route_tab)
        self._build_route_map_panel(self.route_tab)
        self._build_right_panel(self.route_tab)

    def _build_left_panel(self, parent) -> None:
        left = ttk.Frame(parent, padding=8)
        left.grid(row=0, column=0, sticky="nsw")

        slam = ttk.LabelFrame(left, text="SLAM / Map", padding=8)
        slam.pack(fill=tk.X)
        ttk.Button(slam, text="Start Mapping", command=self._start_mapping).grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Cancel Mapping", command=self._cancel_mapping).grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        ttk.Entry(slam, textvariable=self.save_map_name_var, width=18).grid(row=1, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Save Map", command=self._save_map).grid(row=1, column=1, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Refresh Maps", command=self._refresh_maps).grid(row=2, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Load Selected", command=self._load_selected_map).grid(row=2, column=1, sticky="ew", padx=2, pady=2)
        self.map_list = tk.Listbox(slam, height=6, width=32, exportselection=False)
        self.map_list.grid(row=3, column=0, columnspan=2, sticky="ew", padx=2, pady=4)
        ttk.Button(slam, text="Delete Selected", command=lambda: self._delete_selected_map(self.map_list)).grid(row=4, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Switch Idle", command=self._switch_idle).grid(row=5, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Switch Location", command=self._switch_location).grid(row=5, column=1, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Nav Mode ON", command=self._activate_navigation).grid(row=6, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(slam, text="Use Current Pose As Init", command=self._use_current_pose_init).grid(row=6, column=1, sticky="ew", padx=2, pady=2)

        drive = ttk.LabelFrame(left, text="Manual Drive For Mapping", padding=8)
        drive.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(drive, text="Recovery Stand", command=self._recovery_stand).grid(row=0, column=0, sticky="ew", padx=3, pady=3)
        ttk.Button(drive, text="Nav Gait", command=self._prepare_manual_drive).grid(row=0, column=1, sticky="ew", padx=3, pady=3)
        ttk.Button(drive, text="Start Joy Stream", command=self._enable_joystick).grid(row=0, column=2, sticky="ew", padx=3, pady=3)
        ttk.Label(drive, text="Move").grid(row=1, column=0, sticky=tk.W, padx=3, pady=2)
        ttk.Scale(drive, from_=0.10, to=0.80, variable=self.drive_speed_var, orient=tk.HORIZONTAL).grid(row=1, column=1, columnspan=2, sticky="ew", padx=3, pady=2)
        ttk.Label(drive, text="Turn").grid(row=2, column=0, sticky=tk.W, padx=3, pady=2)
        ttk.Scale(drive, from_=0.10, to=0.80, variable=self.turn_speed_var, orient=tk.HORIZONTAL).grid(row=2, column=1, columnspan=2, sticky="ew", padx=3, pady=2)
        self._drive_button(drive, "Forward", 0.0, 1.0, 0.0).grid(row=3, column=1, padx=3, pady=3)
        self._drive_button(drive, "Left", -1.0, 0.0, 0.0).grid(row=4, column=0, padx=3, pady=3)
        ttk.Button(drive, text="Stop", command=self._stop_drive).grid(row=4, column=1, padx=3, pady=3)
        self._drive_button(drive, "Right", 1.0, 0.0, 0.0).grid(row=4, column=2, padx=3, pady=3)
        self._drive_button(drive, "Back", 0.0, -1.0, 0.0).grid(row=5, column=1, padx=3, pady=3)
        self._drive_button(drive, "Turn L", 0.0, 0.0, -1.0).grid(row=6, column=0, padx=3, pady=3)
        self._drive_button(drive, "Turn R", 0.0, 0.0, 1.0).grid(row=6, column=2, padx=3, pady=3)

        info = ttk.LabelFrame(left, text="Live Status", padding=8)
        info.pack(fill=tk.X, pady=(10, 0))
        self.loc_label = ttk.Label(info, text="Localization: —", wraplength=260)
        self.loc_label.pack(anchor=tk.W)
        self.nav_label = ttk.Label(info, text="Nav: —", wraplength=260)
        self.nav_label.pack(anchor=tk.W, pady=(4, 0))

    def _build_mapping_map_panel(self, parent) -> None:
        center = ttk.LabelFrame(parent, text="Live Mapping Map", padding=8)
        center.grid(row=0, column=1, sticky="nsew", padx=(0, 4), pady=8)
        center.rowconfigure(0, weight=1)
        center.columnconfigure(0, weight=1)
        self.mapping_fig = Figure(figsize=(6.5, 6.5), dpi=100)
        self.mapping_ax = self.mapping_fig.add_subplot(111)
        self.mapping_canvas = FigureCanvasTkAgg(self.mapping_fig, master=center)
        self.mapping_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        ttk.Label(
            center,
            text="During mapping this panel refreshes map data from the robot. Some firmware exposes the grid only after Save Map.",
            wraplength=520,
        ).grid(row=1, column=0, sticky="ew", pady=(6, 0))

    def _build_camera_panel(self, parent) -> None:
        video = ttk.LabelFrame(parent, text="Camera Preview", padding=6)
        video.grid(row=0, column=2, sticky="nsew", padx=(4, 8), pady=8)
        video.columnconfigure(1, weight=1)
        video.rowconfigure(1, weight=1)
        ttk.Label(video, text="RTSP").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        ttk.Entry(video, textvariable=self.rtsp_url_var).grid(row=0, column=1, sticky="ew", padx=(0, 4))
        ttk.Button(video, text="Sync IP", command=self._sync_rtsp_url).grid(row=0, column=2, padx=2)
        ttk.Button(video, text="Start Camera", command=self._start_video).grid(row=0, column=3, padx=2)
        ttk.Button(video, text="Stop Camera", command=self._stop_video).grid(row=0, column=4, padx=2)
        self.video_label = tk.Label(video, text="Camera stopped", bg="#111827", fg="#e5e7eb", width=64, height=24)
        self.video_label.grid(row=1, column=0, columnspan=5, sticky="nsew", pady=(6, 0))
        ttk.Label(video, textvariable=self.video_status_var).grid(row=2, column=0, columnspan=5, sticky="ew", pady=(4, 0))

    def _build_route_tools_panel(self, parent) -> None:
        tools = ttk.Frame(parent, padding=8)
        tools.grid(row=0, column=0, sticky="nsw")

        maps = ttk.LabelFrame(tools, text="Select Map", padding=8)
        maps.pack(fill=tk.X)
        ttk.Button(maps, text="Refresh Maps", command=self._refresh_maps).grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        ttk.Button(maps, text="Load Selected", command=self._load_selected_route_map).grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        self.route_map_list = tk.Listbox(maps, height=8, width=32, exportselection=False)
        self.route_map_list.grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=4)
        ttk.Button(maps, text="Delete Selected", command=lambda: self._delete_selected_map(self.route_map_list)).grid(row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2)

        click = ttk.LabelFrame(tools, text="Map Click Mode", padding=8)
        click.pack(fill=tk.X, pady=(10, 0))
        ttk.Radiobutton(click, text="Init Pose", variable=self.map_click_mode_var, value="init").pack(anchor=tk.W)
        ttk.Radiobutton(click, text="Route Point", variable=self.map_click_mode_var, value="point").pack(anchor=tk.W)
        ttk.Button(click, text="Use Current Pose As Init", command=self._use_current_pose_init).pack(fill=tk.X, pady=(6, 0))

        init = ttk.LabelFrame(tools, text="Initial Pose", padding=8)
        init.pack(fill=tk.X, pady=(10, 0))
        self.init_label = ttk.Label(init, text="Init: —", wraplength=260)
        self.init_label.pack(anchor=tk.W)

        hint = ttk.LabelFrame(tools, text="Route Workflow", padding=8)
        hint.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(
            hint,
            text="1. Refresh and load a saved map.\n2. Choose Init Pose and click the map.\n3. Choose Route Point and click targets.\n4. Select each target and add actions.",
            wraplength=260,
        ).pack(anchor=tk.W)

    def _build_route_map_panel(self, parent) -> None:
        center = ttk.Frame(parent, padding=8)
        center.grid(row=0, column=1, sticky="nsew")
        center.rowconfigure(0, weight=1)
        center.columnconfigure(0, weight=1)
        self.fig = Figure(figsize=(7.0, 6.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=center)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.canvas.mpl_connect("button_press_event", self._on_map_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_map_motion)
        self.canvas.mpl_connect("button_release_event", self._on_map_release)
        ttk.Label(
            center,
            text="Route map: choose Init Pose or Route Point on the left. Right-drag sets yaw.",
        ).grid(row=1, column=0, sticky="ew", pady=(6, 0))

    def _build_right_panel(self, parent) -> None:
        right = ttk.Frame(parent, padding=8)
        right.grid(row=0, column=2, sticky="nse")

        points = ttk.LabelFrame(right, text="Route Points", padding=8)
        points.pack(fill=tk.BOTH, expand=True)
        self.point_list = tk.Listbox(points, height=12, width=38, exportselection=False)
        self.point_list.pack(fill=tk.BOTH, expand=True)
        self.point_list.bind("<<ListboxSelect>>", self._on_point_select)
        row = ttk.Frame(points)
        row.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(row, text="Update", command=self._update_selected_point).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Delete", command=self._delete_selected_point).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Move Up", command=lambda: self._move_point(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Move Down", command=lambda: self._move_point(1)).pack(side=tk.LEFT, padx=2)

        form = ttk.LabelFrame(right, text="Selected Point", padding=8)
        form.pack(fill=tk.X, pady=(8, 0))
        fields = [
            ("Name", self.point_name_var),
            ("X", self.point_x_var),
            ("Y", self.point_y_var),
            ("Yaw", self.point_yaw_var),
            ("Timeout", self.point_timeout_var),
            ("Wait", self.point_wait_var),
        ]
        for r, (label, var) in enumerate(fields):
            ttk.Label(form, text=label).grid(row=r, column=0, sticky=tk.W, pady=2)
            ttk.Entry(form, textvariable=var, width=24).grid(row=r, column=1, sticky="ew", pady=2)

        actions = ttk.LabelFrame(right, text="Point Actions", padding=8)
        actions.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.action_list = tk.Listbox(actions, height=8, width=38, exportselection=False)
        self.action_list.pack(fill=tk.BOTH, expand=True)
        ttk.Button(actions, text="Delete Selected Action", command=self._delete_selected_action).pack(anchor=tk.W, pady=(4, 0))

        add = ttk.LabelFrame(right, text="Add Action", padding=8)
        add.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(add, text="Type").grid(row=0, column=0, sticky=tk.W)
        ttk.Combobox(
            add,
            textvariable=self.action_type_var,
            values=("set_head", "capture_meter", "capture_leak", "speak", "sleep"),
            width=18,
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", pady=2)
        add_fields = [
            ("ROI", self.action_roi_var),
            ("Speech", self.action_speech_var),
            ("Head Pitch", self.action_head_pitch_var),
            ("Retries", self.action_retries_var),
            ("Min Conf", self.action_min_conf_var),
            ("Leak Color Hint", self.action_leak_color_var),
            ("Leak Ratio", self.action_leak_ratio_var),
        ]
        for r, (label, var) in enumerate(add_fields, start=1):
            ttk.Label(add, text=label).grid(row=r, column=0, sticky=tk.W, pady=2)
            ttk.Entry(add, textvariable=var, width=24).grid(row=r, column=1, sticky="ew", pady=2)
        ttk.Button(add, text="Add Action To Point", command=self._add_action_to_point).grid(row=8, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        save = ttk.LabelFrame(right, text="Route File", padding=8)
        save.pack(fill=tk.X, pady=(8, 0))
        ttk.Entry(save, textvariable=self.route_path_var, width=36).pack(fill=tk.X)
        btnrow = ttk.Frame(save)
        btnrow.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btnrow, text="Browse", command=self._browse_route_path).pack(side=tk.LEFT, padx=2)
        ttk.Button(btnrow, text="Load", command=self._load_route).pack(side=tk.LEFT, padx=2)
        ttk.Button(btnrow, text="Save", command=self._save_route).pack(side=tk.LEFT, padx=2)
        ttk.Button(btnrow, text="Execute", command=self._execute_route).pack(side=tk.LEFT, padx=2)

        vlm = ttk.LabelFrame(right, text="VLM API", padding=8)
        vlm.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(vlm, text="Provider").grid(row=0, column=0, sticky=tk.W, pady=2)
        ttk.Combobox(
            vlm,
            textvariable=self.vlm_provider_var,
            values=("ollama", "qwen-cloud"),
            width=18,
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", pady=2)
        for row_index, (label, var) in enumerate(
            (
                ("Model", self.model_var),
                ("Qwen URL", self.qwen_url_var),
                ("API Key", self.qwen_api_key_var),
            ),
            start=1,
        ):
            ttk.Label(vlm, text=label).grid(row=row_index, column=0, sticky=tk.W, pady=2)
            show = "*" if label == "API Key" else ""
            ttk.Entry(vlm, textvariable=var, width=24, show=show).grid(row=row_index, column=1, sticky="ew", pady=2)
        ttk.Checkbutton(vlm, text="No Proxy", variable=self.no_proxy_var).grid(
            row=4, column=0, columnspan=2, sticky=tk.W
        )

    def _drive_button(self, parent, text: str, lx: float, ly: float, rx: float) -> ttk.Button:
        btn = ttk.Button(parent, text=text)
        btn.bind("<ButtonPress-1>", lambda _e: self._start_drive(lx, ly, rx))
        btn.bind("<ButtonRelease-1>", lambda _e: self._stop_drive())
        return btn

    def _connect(self) -> None:
        if self.connected:
            return
        try:
            self.dog = LatestVizNavTask3(
                self.local_ip_var.get().strip(),
                self.robot_ip_var.get().strip(),
                self.args.no_robot,
            )
            self.dog.connect()
            self.connected = True
            self._drive_prepared = False
            self.status_var.set(self.dog.connection_message or "Connected (latest viz_nav.py)")
            self._sync_rtsp_url()
            self._start_video()
        except Exception as exc:
            self.dog = None
            messagebox.showerror("Connect failed", str(exc))

    def _disconnect(self) -> None:
        self._stop_drive()
        if self.dog:
            self.dog.disconnect()
        self.dog = None
        self._stop_video()
        self.connected = False
        self._drive_prepared = False
        self.status_var.set("Disconnected")

    def _dog(self) -> LatestVizNavTask3:
        if not self.dog or not self.connected:
            raise RuntimeError("Connect first")
        return self.dog

    def _run_dog(self, fn, label: str) -> None:
        try:
            fn()
            self.status_var.set(f"{label}: ok")
        except Exception as exc:
            self.status_var.set(f"{label}: failed")
            messagebox.showerror(label, str(exc))

    def _start_mapping(self) -> None:
        def _do() -> None:
            try:
                self._dog().switch_idle()
                time.sleep(0.5)
            except Exception as exc:
                logging.warning("switch_idle before mapping failed: %s", exc)
            self._dog().start_mapping()
            self.mapping_active = True
            self.current_map_name = ""
            self.map_array = None

        self._run_dog(_do, "start_mapping")

    def _cancel_mapping(self) -> None:
        def _do() -> None:
            self._dog().cancel_mapping()
            self.mapping_active = False

        self._run_dog(_do, "cancel_mapping")

    def _save_map(self) -> None:
        name = self.save_map_name_var.get().strip() or "task3_map"
        def _do() -> None:
            self._dog().save_map(name)
            self.mapping_active = False

        self._run_dog(_do, "save_map")
        self.root.after(700, self._refresh_maps)
        self.root.after(1800, self._refresh_maps)
        self.root.after(3500, self._refresh_maps)

    def _refresh_maps(self) -> None:
        try:
            current, infos = self._dog().get_map_infos()
            self.current_map_name = current
            self.map_infos = infos
            self._populate_map_lists()
            self.status_var.set(f"maps={len(infos)} current={current or '-'}")
        except Exception as exc:
            messagebox.showerror("Refresh maps failed", str(exc))

    def _populate_map_lists(self) -> None:
        for list_name in ("map_list", "route_map_list"):
            if not hasattr(self, list_name):
                continue
            widget = getattr(self, list_name)
            widget.delete(0, tk.END)
            for info in self.map_infos:
                widget.insert(tk.END, info.map_name)

    def _refresh_live_map_from_robot(self) -> None:
        if not self.connected or not self.dog:
            return
        current, infos = self.dog.get_map_infos()
        self.current_map_name = current or self.current_map_name
        self.map_infos = infos
        self._populate_map_lists()
        chosen = None
        if current:
            chosen = next((info for info in infos if str(info.map_name) == str(current)), None)
        if chosen is None and self.current_map_name:
            chosen = next((info for info in infos if str(info.map_name) == str(self.current_map_name)), None)
        if chosen is None and infos and self.mapping_active:
            chosen = infos[-1]
        if chosen is None:
            return
        arr, origin, resolution, name = self.dog.get_map_raster(chosen)
        if arr is not None:
            self.map_array = arr
            self.map_origin = origin
            self.map_resolution = resolution
            self.current_map_name = name

    def _load_selected_map(self) -> None:
        sel = self.map_list.curselection()
        if not sel:
            return
        self._load_map_info(self.map_infos[sel[0]])

    def _load_selected_route_map(self) -> None:
        sel = self.route_map_list.curselection()
        if not sel:
            return
        self._load_map_info(self.map_infos[sel[0]])

    def _load_map_info(self, info: Any) -> None:
        try:
            self._dog().load_map(info.map_name)
            arr, origin, resolution, name = self._dog().get_map_raster(info)
            self.map_array = arr
            self.map_origin = origin
            self.map_resolution = resolution
            self.current_map_name = name
            self.status_var.set(f"loaded map {name}")
            self._redraw_map()
        except Exception as exc:
            messagebox.showerror("Load map failed", str(exc))

    def _delete_selected_map(self, listbox) -> None:
        sel = listbox.curselection()
        if not sel:
            messagebox.showwarning("Delete Map", "Select a map first")
            return
        info = self.map_infos[sel[0]]
        name = str(info.map_name)
        if not messagebox.askyesno("Delete Map", f"Delete map '{name}'?"):
            return
        try:
            self._dog().delete_map(name)
            if self.current_map_name == name:
                self.current_map_name = ""
                self.map_array = None
            self.status_var.set(f"deleted map {name}")
            self._refresh_maps()
        except Exception as exc:
            messagebox.showerror("Delete Map failed", str(exc))

    def _switch_location(self) -> None:
        self._run_dog(lambda: self._dog().switch_location(), "switch_location")

    def _switch_idle(self) -> None:
        self._run_dog(lambda: self._dog().switch_idle(), "switch_idle")

    def _activate_navigation(self) -> None:
        self._run_dog(lambda: self._dog().activate_navigation(), "activate_navigation")

    def _recovery_stand(self) -> None:
        self._run_dog(lambda: self._dog().recovery_stand(), "recovery_stand")
        self._drive_prepared = False

    def _prepare_manual_drive(self) -> None:
        def _do() -> None:
            self._dog().prepare_manual_drive()
            self._drive_prepared = True

        self._run_dog(_do, "prepare_manual_drive")

    def _enable_joystick(self) -> None:
        def _do() -> None:
            if not self._drive_prepared:
                self._dog().prepare_manual_drive()
                self._drive_prepared = True
            self._start_joy_loop()

        self._run_dog(_do, "start_joystick_stream")

    def _use_current_pose_init(self) -> None:
        if self.localization_pose is None:
            messagebox.showwarning("Init pose", "No localized pose available")
            return
        x, y, yaw = self.localization_pose
        self.init_pose = (x, y, yaw)
        if hasattr(self, "init_label"):
            self.init_label.config(text=f"Init: ({x:.2f}, {y:.2f}) yaw={yaw:.2f}")
        self.status_var.set(f"init pose selected ({x:.2f},{y:.2f},{yaw:.2f})")

    def _start_joy_loop(self) -> None:
        dog = self._dog()
        if dog.joystick_streaming:
            self._joy_running = True
            return
        self._joy_running = True
        dog.start_joystick_stream(lambda: self._joy_axes)

    def _start_drive(self, lx: float, ly: float, rx: float) -> None:
        if self.connected and self.dog and not self._drive_prepared:
            try:
                self.dog.prepare_manual_drive()
                self._drive_prepared = True
            except Exception as exc:
                self.status_var.set(f"prepare drive failed: {exc}")
                return
        move_speed = float(self.drive_speed_var.get())
        turn_speed = float(self.turn_speed_var.get())
        self._joy_axes = (lx * move_speed, ly * move_speed, rx * turn_speed, 0.0)
        if self.connected and self.dog and not self.dog.joystick_streaming:
            try:
                self._start_joy_loop()
            except Exception as exc:
                self._joy_axes = (0.0, 0.0, 0.0, 0.0)
                self.status_var.set(f"start joystick stream failed: {exc}")

    def _stop_drive(self) -> None:
        self._joy_axes = (0.0, 0.0, 0.0, 0.0)
        self._joy_running = False
        if self.connected and self.dog:
            try:
                self.dog.stop_joystick_stream(send_zero=True)
            except Exception:
                pass

    def _sync_rtsp_url(self) -> None:
        self.rtsp_url_var.set(self._default_rtsp_url())

    def _start_video(self) -> None:
        if _VIDEO_IMPORT_ERROR is not None:
            self.video_status_var.set(f"Camera unavailable: {_VIDEO_IMPORT_ERROR}")
            return
        if self._video_thread and self._video_thread.is_alive():
            return
        self._video_running = True
        self.video_status_var.set("Camera: connecting")
        self._video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self._video_thread.start()

    def _stop_video(self) -> None:
        self._video_running = False
        source = self._video_source
        self._video_source = None
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        if self._video_thread:
            self._video_thread.join(timeout=1.0)
            self._video_thread = None
        with self._video_lock:
            self._video_frame = None
        if hasattr(self, "video_label"):
            self.video_label.config(image="", text="Camera stopped")
        self.video_status_var.set("Camera: stopped")

    def _set_video_status(self, text: str) -> None:
        self.root.after(0, lambda: self.video_status_var.set(text))

    def _video_loop(self) -> None:
        url = self.rtsp_url_var.get().strip()
        source = RtspFrameSource(url)
        self._video_source = source
        try:
            first = source.open()
            with self._video_lock:
                self._video_frame = first
            self._set_video_status(f"Camera: playing {source.url}")
            while self._video_running:
                frame = source.read(timeout_s=1.0)
                if frame is not None:
                    with self._video_lock:
                        self._video_frame = frame
                time.sleep(0.03)
        except Exception as exc:
            if self._video_running:
                logging.warning("camera preview failed: %s", exc)
                self._set_video_status(f"Camera failed: {exc}")
        finally:
            try:
                source.close()
            except Exception:
                pass
            if self._video_source is source:
                self._video_source = None

    def _schedule_video_frame(self) -> None:
        if hasattr(self, "video_label") and Image is not None and ImageTk is not None:
            frame = None
            with self._video_lock:
                if self._video_frame is not None:
                    frame = self._video_frame.copy()
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                max_w = max(320, self.video_label.winfo_width() or 640)
                max_h = max(260, self.video_label.winfo_height() or 480)
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
                image.thumbnail((max_w, max_h), resample)
                photo = ImageTk.PhotoImage(image=image)
                self._video_photo = photo
                self.video_label.config(image=photo, text="")
        self.root.after(80, self._schedule_video_frame)

    def _on_key_press(self, event) -> None:
        key = event.keysym.lower()
        mapping = {
            "w": (0.0, 1.0, 0.0),
            "s": (0.0, -1.0, 0.0),
            "a": (-1.0, 0.0, 0.0),
            "d": (1.0, 0.0, 0.0),
            "t": (0.0, 0.0, -1.0),
            "g": (0.0, 0.0, 1.0),
        }
        if key in mapping:
            self._start_drive(*mapping[key])

    def _on_key_release(self, event) -> None:
        if event.keysym.lower() in {"w", "s", "a", "d", "t", "g"}:
            self._stop_drive()

    def _schedule_poll(self) -> None:
        if self.connected and self.dog:
            try:
                pose = self.dog.get_pose()
                if pose:
                    self.localization_pose = pose
                    self.loc_label.config(text=f"Localization: ({pose[0]:.2f}, {pose[1]:.2f}) yaw={pose[2]:.2f}")
                self.nav_status_text = self.dog.get_nav_status_text()
                self.nav_label.config(text=f"Nav: {self.nav_status_text}")
            except Exception as exc:
                logging.debug("poll: %s", exc)
        self.root.after(700, self._schedule_poll)

    def _schedule_redraw(self) -> None:
        self._redraw_map()
        self._redraw_mapping_map()
        self.root.after(700, self._schedule_redraw)

    def _schedule_live_map_refresh(self) -> None:
        if self.connected and self.dog:
            try:
                self._refresh_live_map_from_robot()
            except Exception as exc:
                logging.debug("live map refresh: %s", exc)
        self.root.after(1500 if self.mapping_active else 3000, self._schedule_live_map_refresh)

    def _draw_map_on_axis(self, ax, canvas, title_suffix: str = "") -> None:
        ax.clear()
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#d1d5db", linewidth=0.5)
        if self.map_array is not None:
            h, w = self.map_array.shape
            extent = [
                self.map_origin[0],
                self.map_origin[0] + w * self.map_resolution,
                self.map_origin[1],
                self.map_origin[1] + h * self.map_resolution,
            ]
            ax.imshow(self.map_array, cmap="gray_r", origin="upper", extent=extent)
            title = self.current_map_name or "map"
            ax.set_title(f"{title}{title_suffix}")
        else:
            ax.set_title(f"No map loaded{title_suffix}")
            ax.set_xlim(-2, 4)
            ax.set_ylim(-2, 4)

        if self.localization_pose:
            self._draw_pose_on_axis(ax, self.localization_pose[0], self.localization_pose[1], self.localization_pose[2], "#10b981", "robot")
        if self.init_pose:
            self._draw_pose_on_axis(ax, self.init_pose[0], self.init_pose[1], self.init_pose[2], "#f59e0b", "init")
        if self.route_points:
            xs = [p["x"] for p in self.route_points]
            ys = [p["y"] for p in self.route_points]
            ax.plot(xs, ys, color="#2563eb", linewidth=1.5, alpha=0.7)
        for index, point in enumerate(self.route_points):
            color = "#dc2626" if index == self.selected_index else "#2563eb"
            self._draw_pose_on_axis(ax, float(point["x"]), float(point["y"]), float(point.get("yaw", 0.0)), color, str(index + 1))
        canvas.draw_idle()

    def _redraw_mapping_map(self) -> None:
        if hasattr(self, "mapping_ax") and hasattr(self, "mapping_canvas"):
            self._draw_map_on_axis(self.mapping_ax, self.mapping_canvas, " (live)")

    def _redraw_map(self) -> None:
        if hasattr(self, "ax") and hasattr(self, "canvas"):
            self._draw_map_on_axis(self.ax, self.canvas)

    def _draw_pose(self, x: float, y: float, yaw: float, color: str, label: str) -> None:
        self._draw_pose_on_axis(self.ax, x, y, yaw, color, label)

    def _draw_pose_on_axis(self, ax, x: float, y: float, yaw: float, color: str, label: str) -> None:
        ax.plot(x, y, "o", color=color, ms=7)
        ax.add_patch(
            FancyArrow(
                x,
                y,
                0.35 * math.cos(yaw),
                0.35 * math.sin(yaw),
                width=0.05,
                color=color,
                length_includes_head=True,
            )
        )
        ax.text(x, y, f" {label}", color=color, fontsize=9)

    def _on_map_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        x, y = round(float(event.xdata), 3), round(float(event.ydata), 3)
        mode = self.map_click_mode_var.get()
        if getattr(event, "button", 1) == 1:
            if mode == "init":
                self._set_init_pose(x, y, self.init_pose[2] if self.init_pose else 0.0)
                return
            idx = self._nearest_point_index(x, y)
            if idx is not None:
                self._select_point(idx)
            else:
                self._add_point(x, y, 0.0)
        elif getattr(event, "button", None) == 3 and mode == "init" and self.init_pose is not None:
            self._rotate_active = True
            self._rotate_target = "init"
            self._set_init_yaw_from_xy(x, y)
        elif getattr(event, "button", None) == 3 and self.selected_index is not None:
            self._rotate_active = True
            self._rotate_target = "point"
            self._set_selected_yaw_from_xy(x, y)

    def _on_map_motion(self, event) -> None:
        if not self._rotate_active:
            return
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        if self._rotate_target == "init":
            self._set_init_yaw_from_xy(float(event.xdata), float(event.ydata))
        elif self.selected_index is not None:
            self._set_selected_yaw_from_xy(float(event.xdata), float(event.ydata))

    def _on_map_release(self, event) -> None:
        if getattr(event, "button", None) == 3:
            self._rotate_active = False

    def _nearest_point_index(self, x: float, y: float) -> Optional[int]:
        if not self.route_points:
            return None
        distances = [math.hypot(float(p["x"]) - x, float(p["y"]) - y) for p in self.route_points]
        idx = min(range(len(distances)), key=distances.__getitem__)
        return idx if distances[idx] < 0.25 else None

    def _add_point(self, x: float, y: float, yaw: float) -> None:
        point = {
            "name": f"point_{len(self.route_points) + 1}",
            "x": x,
            "y": y,
            "yaw": yaw,
            "timeout": 40.0,
            "wait": 0.5,
            "actions": [],
        }
        self.route_points.append(point)
        self._refresh_point_list()
        self._select_point(len(self.route_points) - 1)

    def _set_init_pose(self, x: float, y: float, yaw: float) -> None:
        self.init_pose = (round(x, 4), round(y, 4), round(yaw, 4))
        if hasattr(self, "init_label"):
            self.init_label.config(text=f"Init: ({self.init_pose[0]:.2f}, {self.init_pose[1]:.2f}) yaw={self.init_pose[2]:.2f}")
        self._redraw_map()

    def _set_init_yaw_from_xy(self, x: float, y: float) -> None:
        if self.init_pose is None:
            return
        ix, iy, _yaw = self.init_pose
        yaw = math.atan2(y - iy, x - ix)
        self._set_init_pose(ix, iy, yaw)

    def _select_point(self, index: int) -> None:
        if index < 0 or index >= len(self.route_points):
            return
        self.selected_index = index
        self.point_list.selection_clear(0, tk.END)
        self.point_list.selection_set(index)
        point = self.route_points[index]
        self.point_name_var.set(str(point.get("name", f"point_{index + 1}")))
        self.point_x_var.set(float(point.get("x", 0.0)))
        self.point_y_var.set(float(point.get("y", 0.0)))
        self.point_yaw_var.set(float(point.get("yaw", 0.0)))
        self.point_timeout_var.set(float(point.get("timeout", 40.0)))
        self.point_wait_var.set(float(point.get("wait", 0.5)))
        self._refresh_action_list()
        self._redraw_map()

    def _on_point_select(self, _event=None) -> None:
        sel = self.point_list.curselection()
        if sel:
            self._select_point(sel[0])

    def _refresh_point_list(self) -> None:
        self.point_list.delete(0, tk.END)
        for index, point in enumerate(self.route_points, start=1):
            self.point_list.insert(tk.END, f"{index}. {point.get('name')} ({point.get('x'):.2f}, {point.get('y'):.2f})")

    def _update_selected_point(self) -> None:
        if self.selected_index is None:
            return
        point = self.route_points[self.selected_index]
        point.update(
            {
                "name": self.point_name_var.get().strip() or f"point_{self.selected_index + 1}",
                "x": round(float(self.point_x_var.get()), 4),
                "y": round(float(self.point_y_var.get()), 4),
                "yaw": round(float(self.point_yaw_var.get()), 4),
                "timeout": float(self.point_timeout_var.get()),
                "wait": float(self.point_wait_var.get()),
            }
        )
        self._refresh_point_list()
        self._select_point(self.selected_index)

    def _delete_selected_point(self) -> None:
        if self.selected_index is None:
            return
        del self.route_points[self.selected_index]
        self.selected_index = None
        self._refresh_point_list()
        self.action_list.delete(0, tk.END)
        if self.route_points:
            self._select_point(min(len(self.route_points) - 1, 0))

    def _move_point(self, delta: int) -> None:
        if self.selected_index is None:
            return
        new_index = self.selected_index + delta
        if new_index < 0 or new_index >= len(self.route_points):
            return
        self.route_points[self.selected_index], self.route_points[new_index] = self.route_points[new_index], self.route_points[self.selected_index]
        self._refresh_point_list()
        self._select_point(new_index)

    def _set_selected_yaw_from_xy(self, x: float, y: float) -> None:
        if self.selected_index is None:
            return
        point = self.route_points[self.selected_index]
        yaw = math.atan2(y - float(point["y"]), x - float(point["x"]))
        point["yaw"] = round(yaw, 4)
        self.point_yaw_var.set(point["yaw"])
        self._redraw_map()

    def _refresh_action_list(self) -> None:
        self.action_list.delete(0, tk.END)
        if self.selected_index is None:
            return
        for index, action in enumerate(self.route_points[self.selected_index].get("actions", []), start=1):
            self.action_list.insert(tk.END, f"{index}. {action.get('type')} {action.get('name', '')}")

    def _add_action_to_point(self) -> None:
        if self.selected_index is None:
            return
        point = self.route_points[self.selected_index]
        action_type = self.action_type_var.get()
        base_name = f"{point.get('name')}_{action_type}_{len(point.get('actions', [])) + 1}"
        if action_type == "set_head":
            action = {"type": "set_head", "name": base_name, "roll": 0.0, "pitch": float(self.action_head_pitch_var.get()), "yaw": 0.0, "unit": "rad", "settle": 0.4}
        elif action_type == "capture_meter":
            action = {"type": "capture_meter", "name": base_name, "roi": self._roi_or_none(), "retries": int(self.action_retries_var.get()), "min_confidence": float(self.action_min_conf_var.get()), "speech": self.action_speech_var.get()}
        elif action_type == "capture_leak":
            action = {"type": "capture_leak", "name": base_name, "roi": self._roi_or_none(), "color": self.action_leak_color_var.get(), "min_area_ratio": float(self.action_leak_ratio_var.get()), "speech_present": "检测到存在泄漏", "speech_absent": "未检测到泄漏"}
        elif action_type == "speak":
            action = {"type": "speak", "name": base_name, "text": self.action_speech_var.get()}
        else:
            action = {"type": "sleep", "name": base_name, "seconds": max(0.0, float(self.point_wait_var.get()))}
        point.setdefault("actions", []).append(action)
        self._refresh_action_list()

    def _roi_or_none(self) -> Optional[list[int]]:
        text = self.action_roi_var.get().strip()
        if not text:
            return None
        parts = [int(part.strip()) for part in text.split(",")]
        if len(parts) != 4:
            raise ValueError("ROI must be x,y,w,h")
        return parts

    def _delete_selected_action(self) -> None:
        if self.selected_index is None:
            return
        sel = self.action_list.curselection()
        if not sel:
            return
        actions = self.route_points[self.selected_index].get("actions", [])
        del actions[sel[0]]
        self._refresh_action_list()

    def _script_dict(self) -> dict[str, Any]:
        script = {
            "version": 3,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "sdk_reference": "magicdog_sdk-latest/example/python/viz_nav/viz_nav.py",
            "local_ip": self.local_ip_var.get().strip(),
            "robot_ip": self.robot_ip_var.get().strip(),
            "rtsp_url": self.rtsp_url_var.get().strip() or self._default_rtsp_url(),
            "map_name": self.current_map_name,
            "vlm_provider": self.vlm_provider_var.get(),
            "model": self.model_var.get().strip(),
            "auto_switch_location": True,
            "auto_activate_navigation": True,
            "route_points": self.route_points,
        }
        init_pose = self.init_pose or self.localization_pose
        if init_pose:
            script["init_pose"] = {"x": init_pose[0], "y": init_pose[1], "yaw": init_pose[2]}
        script["steps"] = route_points_to_steps(script)
        return script

    def _browse_route_path(self) -> None:
        path = filedialog.asksaveasfilename(
            initialdir=str(TASK3_ROOT / "scripts"),
            initialfile="task3_gui_route.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            self.route_path_var.set(path)

    def _save_route(self) -> None:
        path = Path(self.route_path_var.get())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._script_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.status_var.set(f"saved {path}")

    def _load_route(self) -> None:
        path = filedialog.askopenfilename(initialdir=str(TASK3_ROOT / "scripts"), filetypes=[("JSON", "*.json")])
        if not path:
            return
        script = json.loads(Path(path).read_text(encoding="utf-8"))
        self.route_path_var.set(path)
        self.local_ip_var.set(script.get("local_ip", self.local_ip_var.get()))
        self.robot_ip_var.set(script.get("robot_ip", self.robot_ip_var.get()))
        self.rtsp_url_var.set(script.get("rtsp_url", self._default_rtsp_url()))
        self.vlm_provider_var.set(script.get("vlm_provider", self.vlm_provider_var.get()))
        self.model_var.set(script.get("model", self.model_var.get()))
        self.current_map_name = script.get("map_name", "")
        init_pose = script.get("init_pose")
        if isinstance(init_pose, dict):
            self.init_pose = (
                float(init_pose.get("x", 0.0)),
                float(init_pose.get("y", 0.0)),
                float(init_pose.get("yaw", 0.0)),
            )
            if hasattr(self, "init_label"):
                self.init_label.config(text=f"Init: ({self.init_pose[0]:.2f}, {self.init_pose[1]:.2f}) yaw={self.init_pose[2]:.2f}")
        self.route_points = list(script.get("route_points", []))
        self._refresh_point_list()
        if self.route_points:
            self._select_point(0)
        self.status_var.set(f"loaded route {path}")

    def _execute_route(self) -> None:
        self._save_route()
        script = self.route_path_var.get()
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("task3_recorder_executor.py")),
            "execute",
            "--script",
            script,
            "--local-ip",
            self.local_ip_var.get().strip(),
            "--robot-ip",
            self.robot_ip_var.get().strip(),
            "--rtsp-port",
            str(self.rtsp_port_var.get()),
            "--vlm-provider",
            self.vlm_provider_var.get(),
            "--model",
            self.model_var.get().strip(),
        ]
        rtsp_url = self.rtsp_url_var.get().strip()
        if rtsp_url:
            cmd.extend(["--rtsp-url", rtsp_url])
        if self.vlm_provider_var.get() == "qwen-cloud":
            cmd.extend(["--qwen-url", self.qwen_url_var.get().strip()])
            api_key = self.qwen_api_key_var.get().strip()
            if api_key:
                cmd.extend(["--qwen-api-key", api_key])
            if self.no_proxy_var.get():
                cmd.append("--no-proxy")
        if self.args.no_robot:
            cmd.append("--no-robot")
        try:
            # Latest viz_nav keeps the joystick stream disabled during autonomous
            # navigation.  Release this GUI's RTSP/gRPC resources before starting
            # the executor so two clients cannot fight over motion or the camera.
            if self.connected:
                self._disconnect()
            env = os.environ.copy()
            runtime_dirs = _latest_sdk_runtime_dirs()
            python_dirs = [str(path) for path in runtime_dirs]
            existing_pythonpath = env.get("PYTHONPATH", "")
            if existing_pythonpath:
                python_dirs.append(existing_pythonpath)
            env["PYTHONPATH"] = os.pathsep.join(python_dirs)

            native_dirs = [
                str(path)
                for path in runtime_dirs
                if path.parent.name == "lib" or path.name == "build"
            ]
            existing_ld_path = env.get("LD_LIBRARY_PATH", "")
            if existing_ld_path:
                native_dirs.append(existing_ld_path)
            if native_dirs:
                env["LD_LIBRARY_PATH"] = os.pathsep.join(native_dirs)

            subprocess.Popen(cmd, cwd=str(WORKSPACE_ROOT), env=env)
            self.status_var.set("executor started with magicdog_sdk-latest")
        except Exception as exc:
            messagebox.showerror("Execute failed", str(exc))

    def _on_close(self) -> None:
        self._stop_video()
        self._disconnect()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MagicDog Task3 route GUI (based on magicdog_sdk-latest viz_nav.py)"
    )
    parser.add_argument("--local-ip", default="192.168.55.10")
    parser.add_argument("--robot-ip", default="192.168.55.200")
    parser.add_argument("--rtsp-port", type=int, default=8082)
    parser.add_argument("--vlm-provider", default="qwen-cloud", choices=("ollama", "qwen-cloud"))
    parser.add_argument("--model", default="qwen-vl-max")
    parser.add_argument("--qwen-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
    parser.add_argument("--qwen-api-key", default=os.environ.get("DASHSCOPE_API_KEY", ""))
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--no-robot", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if _GUI_IMPORT_ERROR is not None:
        raise SystemExit(
            "Cannot start Task3 GUI because Tkinter/Matplotlib Tk support is unavailable. "
            "Install python3-tk / a Tk-enabled Python on the Ubuntu robot host. "
            f"Import error: {_GUI_IMPORT_ERROR}"
        )
    Task3RouteGui(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
