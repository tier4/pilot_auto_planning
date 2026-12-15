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

"""Render the actual plant trace and one optimization horizon without a display."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Polygon


def series(rows, field):
    return [float(row[field]) for row in rows]


def rectangle(x, y, yaw, length, width, offset=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * u - s * v, y + s * u + c * v)
        for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]
        for u, v in [(offset + a * length / 2, b * width / 2)]
    ]


def grouped(path):
    frames = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            frames[int(row["tick"])].append(row)
    return frames


def draw_geometry(axis, geometry):
    points = [row for row in geometry if row["type"] == "vegetation"]
    if points:
        axis.scatter(series(points, "x"), series(points, "y"), s=10, color="forestgreen",
                     label="Vegetation")
    for row in geometry:
        if row["type"] == "border":
            axis.plot([float(row["x"]), float(row["x1"])],
                      [float(row["y"]), float(row["y1"])], color="0.4")


def animate(directory, plant):
    """Render only executed states and their corresponding solver attempts."""
    from matplotlib.animation import FFMpegWriter

    import yaml

    report = yaml.safe_load((directory / "summary.yaml").read_text())
    frames = grouped(directory / "horizons.csv")
    objects = grouped(directory / "objects.csv")
    with (directory / "geometry.csv").open() as stream:
        geometry = list(csv.DictReader(stream))
    fig = Figure(figsize=(12, 5))
    xy, speed = fig.subplots(2, height_ratios=[2, 1])
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.07, right=0.98, hspace=0.4)
    times = series(plant, "t")
    speed.plot(times, series(plant, "v"), color="seagreen")
    cursor = speed.axvline(0, color="black", lw=1)
    speed.set(xlabel="Executed time (s)", ylabel="Speed (m/s)", xlim=(0, max(1, times[-1])))
    speed.grid(alpha=0.2)
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(directory / "scenario.mp4"), dpi=120):
        for tick, state in enumerate(plant):
            xy.clear()
            x, y, yaw = (float(state[k]) for k in ["x", "y", "yaw"])
            draw_geometry(xy, geometry)
            for row in objects[tick]:
                box = rectangle(*(float(row[k]) for k in ("x", "y", "yaw", "length", "width")))
                xy.add_patch(Polygon(box, color="firebrick", alpha=0.7))
                xy.text(float(row["x"]), float(row["y"]) + 1.1, row["id"],
                        ha="center", clip_on=True, fontsize=8)
            frame = frames[tick]
            status = frame[0]["status"] if frame else "finished"
            if frame:
                xy.plot(series(frame, "ref_x"), series(frame, "ref_y"), "--", label="Reference")
                if status == "accepted":
                    xy.plot(series(frame, "x"), series(frame, "y"), color="darkorange",
                            label="MPPI horizon")
            xy.plot(series(plant[:tick + 1], "x"), series(plant[:tick + 1], "y"),
                    color="seagreen", label="Executed")
            ego = rectangle(x, y, yaw, report["vehicle_length_m"], report["vehicle_width_m"],
                            report["axle_offset_m"])
            xy.add_patch(Polygon(ego, color="seagreen", alpha=0.8))
            xy.set_aspect("equal", adjustable="box")
            xy.set(xlim=(x - 16, x + 60), ylim=(y - 7, y + 7), ylabel="Map Y (m)")
            xy.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, fontsize=8)
            xy.grid(alpha=0.15)
            cursor.set_xdata([times[tick]] * 2)
            fig.suptitle(f"MPPI   /   {times[tick]:.1f} s   /   {status}   /   "
                         f"{float(state['v']):.2f} m/s")
            writer.grab_frame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tick", type=int, default=0)
    parser.add_argument("--animate", action="store_true", help="Also write scenario.mp4 via ffmpeg")
    args = parser.parse_args()
    with (args.directory / "plant.csv").open() as stream:
        plant = list(csv.DictReader(stream))
    with (args.directory / "horizons.csv").open() as stream:
        frame = [row for row in csv.DictReader(stream) if int(row["tick"]) == args.tick]
    if not frame:
        parser.error("No horizon for the selected tick")

    if args.animate:
        animate(args.directory, plant)

    single_frame = len(plant) <= 2
    fig = Figure(figsize=(12, 6 if single_frame else 9), layout="constrained")
    if single_frame:
        xy, speed = fig.subplots(2, height_ratios=[2, 1])
        times = [0.1 * step for step in series(frame, "step")]
        speed.plot(times, series(frame, "ref_v"), "--", label="Reference")
        speed.plot(times, series(frame, "v"), label="Output")
        speed.set(xlabel="Time from ego state (s)", ylabel="Speed (m/s)")
    else:
        xy, errors, motion, steering = fig.subplots(4, height_ratios=[2, 1, 1, 1])
        times = series(plant, "t")
        for axis, field, label in [
            (errors, "lateral_error", "Cross-track (m)"),
            (errors, "heading_error", "Heading error (rad)"),
            (motion, "v", "Speed (m/s)"),
            (motion, "accel", "Acceleration (m/s²)"),
            (steering, "steer", "Tire angle (rad)"),
            (steering, "steer_cmd", "Command (rad)"),
        ]:
            axis.plot(times, series(plant, field), label=label)
        steering.set_xlabel("Time (s)")
    xy.plot(series(frame, "ref_x"), series(frame, "ref_y"), "--", label="Reference")
    xy.plot(series(frame, "x"), series(frame, "y"), label="Output / " + frame[0]["status"])
    xy.plot(
        series(plant, "x"), series(plant, "y"), marker="o" if single_frame else None, label="Executed"
    )
    with (args.directory / "geometry.csv").open() as stream:
        draw_geometry(xy, list(csv.DictReader(stream)))
    tracks = args.directory / "objects.csv"
    if tracks.exists():
        objects = grouped(tracks)
        for row in objects[args.tick]:
            box = rectangle(*(float(row[k]) for k in ("x", "y", "yaw", "length", "width")))
            xy.add_patch(Polygon(box, color="tab:red", alpha=0.5))
            trace = [r for k in range(args.tick, args.tick + len(frame) + 1)
                     for r in objects.get(k, []) if r["id"] == row["id"]]
            xy.plot(series(trace, "x"), series(trace, "y"), ":", color="tab:red")
    else:
        with (args.directory / "geometry.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["type"] != "object":
                    continue
                angle = float(row["yaw"])
                vx = float(row["v"]) * math.cos(angle)
                vy = float(row["v"]) * math.sin(angle)
                x = float(row["x"]) + args.tick * 0.1 * vx
                y = float(row["y"]) + args.tick * 0.1 * vy
                box = rectangle(x, y, angle, float(row["length"]), float(row["width"]))
                xy.add_patch(Polygon(box, color="tab:red", alpha=0.5))
                horizon = 0.1 * len(frame)
                xy.plot([x, x + horizon * vx], [y, y + horizon * vy], ":", color="tab:red")
    xy.set(xlabel="Map X (m)", ylabel="Map Y (m)", title=f"MPPI at tick {args.tick}")
    xy.set_aspect("equal", adjustable="datalim")
    extent = series(frame, "ref_x") + series(frame, "x") + series(plant, "x")
    xy.set_xlim(min(extent) - 3, max(extent) + 3)
    for axis in fig.axes:
        axis.legend()
        axis.grid(alpha=0.25)
    fig.savefig(args.directory / "scenario.png", dpi=140)


if __name__ == "__main__":
    main()
