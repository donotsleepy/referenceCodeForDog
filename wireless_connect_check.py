#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import logging
import signal
import sys
import time

import magicdog_python as magicdog


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


class WirelessMagicDog:
    def __init__(self, local_ip, robot_ip):
        self.local_ip = local_ip
        self.robot_ip = robot_ip
        self.robot = None
        self.high = None
        self.slam = None
        self.audio = None
        self.connected = False

    @staticmethod
    def _ok(status):
        return status.code == magicdog.ErrorCode.OK

    @staticmethod
    def _motion_and_slam_features():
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

    def connect(self):
        logging.info("Creating MagicRobot")
        self.robot = magicdog.MagicRobot()

        features = self._motion_and_slam_features()
        logging.info(
            "Initializing GrpcOnly: local_ip=%s robot_ip=%s features=HIGH_LEVEL_MOTION|SLAM_NAVIGATION",
            self.local_ip,
            self.robot_ip,
        )
        if not self.robot.initialize_grpc_only(self.local_ip, features, self.robot_ip):
            raise RuntimeError("initialize_grpc_only failed")

        logging.info("Connecting to robot gRPC service")
        status = self.robot.connect()
        if not self._ok(status):
            raise RuntimeError(f"connect failed: code={status.code} message={status.message}")

        logging.info("Setting motion control level to HIGH_LEVEL")
        status = self.robot.set_motion_control_level(magicdog.ControllerLevel.HIGH_LEVEL)
        if not self._ok(status):
            raise RuntimeError(
                f"set_motion_control_level failed: code={status.code} message={status.message}"
            )

        self.high = self.robot.get_high_level_motion_controller()
        self.slam = self.robot.get_slam_nav_controller()

        logging.info("Enabling joystick command channel")
        status = self.high.enable_joy_stick()
        if not self._ok(status):
            logging.warning("enable_joy_stick failed: code=%s message=%s", status.code, status.message)

        self.connected = True
        logging.info("Wireless SDK connection is ready")

    def setup_audio_optional(self):
        try:
            self.audio = self.robot.get_audio_controller()
            if self.audio.initialize():
                logging.info("Audio initialized: gRPC + audio stream available")
            else:
                logging.info("Audio initialized partially: gRPC TTS may still be available")
        except Exception as exc:
            self.audio = None
            logging.warning("Audio setup skipped: %s", exc)

    def set_navigation_gait(self):
        logging.info("Setting gait to GAIT_DOWN_CLIMB_STAIRS for mapping/navigation")
        status = self.high.set_gait(magicdog.GaitMode.GAIT_DOWN_CLIMB_STAIRS)
        if not self._ok(status):
            raise RuntimeError(f"set_gait failed: code={status.code} message={status.message}")
        logging.info("Navigation gait set")

    def speak(self, text):
        if not self.audio:
            logging.warning("Audio controller unavailable; skip TTS")
            return
        tts = magicdog.TtsCommand()
        tts.id = f"wifi_check_{int(time.time() * 1000)}"
        tts.content = text
        tts.priority = magicdog.TtsPriority.HIGH
        tts.mode = magicdog.TtsMode.CLEARTOP
        status = self.audio.play(tts)
        if not self._ok(status):
            logging.warning("TTS failed: code=%s message=%s", status.code, status.message)
        else:
            logging.info("TTS sent: %s", text)

    def print_status_once(self):
        try:
            status, loc = self.slam.get_current_localization_info()
            if self._ok(status):
                pose = loc.pose
                logging.info(
                    "Localization: localized=%s position=(%.3f, %.3f, %.3f) yaw=%.3f",
                    loc.is_localization,
                    pose.position[0],
                    pose.position[1],
                    pose.position[2],
                    pose.orientation[2],
                )
            else:
                logging.info("Localization query failed: %s", status.message)
        except Exception as exc:
            logging.info("Localization query skipped: %s", exc)

        try:
            status, nav = self.slam.get_nav_task_status()
            if self._ok(status):
                logging.info("Navigation status: id=%s status=%s message=%s", nav.id, nav.status, nav.message)
            else:
                logging.info("Navigation status query failed: %s", status.message)
        except Exception as exc:
            logging.info("Navigation status query skipped: %s", exc)

    def disconnect(self):
        logging.info("Disconnecting")
        try:
            if self.high:
                self.high.disable_joy_stick()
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
        logging.info("Disconnected")


def main():
    parser = argparse.ArgumentParser(description="MagicDog wireless GrpcOnly connection check")
    parser.add_argument("--local-ip", default="192.168.55.10", help="PC IP on the robot WiFi/AP network")
    parser.add_argument("--robot-ip", default="192.168.55.200", help="Robot eame_app gRPC host")
    parser.add_argument("--set-nav-gait", action="store_true", help="Set GAIT_DOWN_CLIMB_STAIRS after connecting")
    parser.add_argument("--audio", action="store_true", help="Initialize audio controller and test TTS")
    parser.add_argument("--hold", type=float, default=10.0, help="Seconds to keep connection alive")
    args = parser.parse_args()

    dog = WirelessMagicDog(args.local_ip, args.robot_ip)

    def handle_signal(signum, frame):
        dog.disconnect()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        dog.connect()
        if args.audio:
            dog.setup_audio_optional()
            dog.speak("无线连接成功")
        if args.set_nav_gait:
            dog.set_navigation_gait()

        deadline = time.time() + max(0.0, args.hold)
        while time.time() < deadline:
            dog.print_status_once()
            time.sleep(1.0)
        return 0
    except Exception as exc:
        logging.error("%s", exc)
        return 1
    finally:
        dog.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
