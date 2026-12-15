#!/usr/bin/env python3
# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the installed plugin with its synthetic ROS inputs. Requires a CUDA device."""

import argparse
from collections import deque
import os
from pathlib import Path
import signal
import subprocess
import time

from autoware_internal_planning_msgs.msg import CandidateTrajectories
from autoware_planning_msgs.msg import Trajectory
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.parameter import Parameter
from std_msgs.msg import Bool


def check(node, namespace, launch, vegetation):
    prefix = "/" + namespace
    modifier = prefix + "/trajectory_modifier"
    enabled = deque(maxlen=4)
    inputs = deque(maxlen=50)
    outputs = deque(maxlen=10)
    attempts = deque(maxlen=10)
    node.create_subscription(
        Bool, modifier + "/debug/mppi/enabled", lambda msg: enabled.append(msg.data), 1
    )
    node.create_subscription(
        CandidateTrajectories,
        prefix + "/reference_trajectories",
        lambda msg: inputs.append(msg.candidate_trajectories[0]),
        1,
    )
    node.create_subscription(Trajectory, prefix + "/trajectory", lambda msg: outputs.append(msg), 1)
    node.create_subscription(
        Trajectory, modifier + "/debug/mppi/optimized_trajectory", lambda msg: attempts.append(msg), 1
    )
    client = node.create_client(
        SetParametersAtomically, modifier + "/set_parameters_atomically"
    )

    def wait_for(condition, label):
        deadline = time.monotonic() + 25
        while not condition():
            if launch.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"Did not observe {label}, enabled history {list(enabled)}")
            rclpy.spin_once(node, timeout_sec=0.1)

    def verify(label, applied, expect_attempt=False, **changes):
        if changes:
            request = SetParametersAtomically.Request()
            request.parameters = [
                Parameter("mppi_optimizer." + key, value=value).to_parameter_msg()
                for key, value in changes.items()
            ]
            future = client.call_async(request)
            wait_for(future.done, label + " parameter response")
            result = future.result().result
            if not result.successful:
                raise RuntimeError(result.reason)
        # Ignore frames queued before the parameter change.
        start = node.get_clock().now().nanoseconds
        enabled.clear()

        def matched():
            if len(enabled) < 2 or any(flag != applied for flag in enabled):
                return False
            for output in outputs:
                stamp = output.header.stamp
                if stamp.sec * 10**9 + stamp.nanosec < start:
                    continue
                if expect_attempt and not any(m.header.stamp == stamp for m in attempts):
                    continue
                for candidate in inputs:
                    if candidate.header.stamp == stamp:
                        return len(output.points) == 80 and (output.points != candidate.points) == applied
            return False

        wait_for(matched, label)
        print("PASS", label, flush=True)

    wait_for(client.service_is_ready, "parameter service")
    if vegetation:
        verify(
            "vegetation disabled", False, optimize_only_on_input_collision=True,
            use_vegetation_pointcloud=False, use_soft_margins_for_input_collision=True,
            trigger_on_road_border_collision=False, trigger_on_static_object_collision=True,
        )
        verify("vegetation activation", True, True, use_vegetation_pointcloud=True)
        # One nanosecond is shorter than the publisher-to-modifier trip.
        verify("stale vegetation ignored", False, vegetation_max_cloud_age_s=1e-9)
        verify("vegetation restored", True, True, vegetation_max_cloud_age_s=0.0)
        return
    verify("primary application", True, True)
    verify("shadow preserves input", False, True, shadow_mode=True)
    verify("disabled pass-through", False, enabled=False, shadow_mode=False)
    verify("clear road gate", False, enabled=True, optimize_only_on_input_collision=True)
    verify("unconditional reactivation", True, True, optimize_only_on_input_collision=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vegetation", action="store_true", help="Check classified cloud activation")
    args = parser.parse_args()
    scene = Path(__file__).resolve().parents[1] / "scenarios/vegetation/single.yaml"
    namespace = f"mppi_check_{os.getpid()}"
    rclpy.init()
    node = rclpy.create_node(namespace + "_observer")
    launch = subprocess.Popen(
        [
            "ros2",
            "launch",
            "autoware_mppi_optimizer",
            "mppi_scenario.launch.xml",
            "test_namespace:=" + namespace,
            *([f"scenario:={scene}"] if args.vegetation else []),
        ],
        start_new_session=True,
    )
    try:
        check(node, namespace, launch, args.vegetation)
    finally:
        if launch.poll() is None:
            launch.send_signal(signal.SIGINT)
            try:
                launch.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGTERM)
                try:
                    launch.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(launch.pid, signal.SIGKILL)
                    launch.wait()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
