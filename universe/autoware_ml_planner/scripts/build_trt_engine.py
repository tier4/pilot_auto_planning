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

"""Build the TensorRT engine for autoware_ml_planner with trtexec, without the node.

The engine is built with the same settings as the node (src/inference/utils.cpp: setup_engine,
autoware_tensorrt_common::TrtCommon) and saved under the name the node looks for, so the node
loads it at startup instead of rebuilding:

    <onnx dir>/<onnx stem>_batch<batch_size>_<precision>.engine

Build on the target machine: an engine only loads with the same TensorRT version and GPU.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRTEXEC = Path("/usr/src/tensorrt/bin/trtexec")
PLUGINS_PACKAGE = "autoware_tensorrt_plugins"
PLUGINS_LIBRARY = "plugins/libautoware_tensorrt_plugins.so"


class BuildError(Exception):
    pass


def info(message: str) -> None:
    print(f"[INFO] {message}", flush=True)


def warn(message: str) -> None:
    print(f"[WARN] {message}", file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the autoware_ml_planner TensorRT engine with trtexec.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        required=True,
        help="ONNX model (base_model_directory / onnx_model_filename)",
    )
    parser.add_argument(
        "--precision", choices=["fp32", "fp16"], default="fp32", help="model.precision"
    )
    parser.add_argument("--batch-size", type=int, default=1, help="batch_size")
    plugins = parser.add_mutually_exclusive_group()
    plugins.add_argument(
        "--plugins",
        type=Path,
        help=f"TensorRT plugin library (plugins_path). Default: {PLUGINS_PACKAGE} from the "
        "sourced ROS workspace if found, otherwise none",
    )
    plugins.add_argument("--no-plugins", action="store_true", help="load no plugin library")
    parser.add_argument(
        "--output",
        type=Path,
        help="engine output path. Default: the path the node looks for (next to the ONNX)",
    )
    parser.add_argument(
        "--trtexec",
        type=Path,
        help=f"trtexec binary. Default: trtexec in PATH, else {DEFAULT_TRTEXEC}",
    )
    parser.add_argument(
        "--workspace-mib", type=int, default=1024, help="workspace memory pool in MiB"
    )
    parser.add_argument(
        "--major-version",
        type=int,
        help="expected metadata.json major_version. Default: ML_PLANNER_WEIGHT_MAJOR_VERSION "
        "from this package's CMakeLists.txt when available, otherwise not checked",
    )
    parser.add_argument(
        "--skip-metadata-check",
        action="store_true",
        help="skip the metadata.json sha256 / major_version check",
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing engine")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    if args.workspace_mib < 1:
        parser.error("--workspace-mib must be a positive integer")
    return args


def engine_path(onnx: Path, batch_size: int, precision: str) -> Path:
    """Return the engine path the node uses (src/inference/utils.cpp: engine_file_path)."""
    return onnx.parent / f"{onnx.stem}_batch{batch_size}_{precision}.engine"


def find_trtexec(trtexec: Path | None) -> Path:
    if trtexec is None:
        found = shutil.which("trtexec")
        if found:
            trtexec = Path(found)
        elif DEFAULT_TRTEXEC.is_file():
            trtexec = DEFAULT_TRTEXEC
        else:
            raise BuildError("trtexec not found. Pass --trtexec or add it to PATH.")
    if not (trtexec.is_file() and os.access(trtexec, os.X_OK)):
        raise BuildError(f"trtexec is not executable: {trtexec}")
    return trtexec


def find_plugins(plugins: Path | None, no_plugins: bool) -> Path | None:
    if no_plugins:
        return None
    if plugins is not None:
        if not plugins.is_file():
            raise BuildError(f"Plugin library not found: {plugins}")
        return plugins
    candidate = find_plugins_in_ros_workspace()
    if candidate is None:
        warn(f"{PLUGINS_PACKAGE} not found; building without plugins.")
    return candidate


def find_plugins_in_ros_workspace() -> Path | None:
    try:
        from ament_index_python.packages import PackageNotFoundError
        from ament_index_python.packages import get_package_share_directory
    except ImportError:
        return None
    try:
        candidate = Path(get_package_share_directory(PLUGINS_PACKAGE)) / PLUGINS_LIBRARY
    except PackageNotFoundError:
        return None
    return candidate if candidate.is_file() else None


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_major_version() -> int | None:
    """Read ML_PLANNER_WEIGHT_MAJOR_VERSION from this package's CMakeLists.txt, if present."""
    cmake = SCRIPT_DIR.parent / "CMakeLists.txt"
    if not cmake.is_file():
        return None
    match = re.search(r"set\(ML_PLANNER_WEIGHT_MAJOR_VERSION\s+(\d+)\)", cmake.read_text())
    return int(match.group(1)) if match else None


def check_metadata(onnx: Path, expected_major: int | None) -> None:
    """Check the model against metadata.json in the same way as the node does before building."""
    metadata_path = onnx.parent / "metadata.json"
    if not metadata_path.is_file():
        raise BuildError(
            f"metadata.json not found next to the ONNX: {metadata_path} "
            "(use --skip-metadata-check to skip)"
        )
    metadata = json.loads(metadata_path.read_text())

    expected_sha = metadata.get("onnx_sha256")
    if not expected_sha:
        raise BuildError(f"onnx_sha256 is missing in {metadata_path}")
    info(f"Verifying sha256 of {onnx} ...")
    actual_sha = sha256sum(onnx)
    if actual_sha != expected_sha:
        raise BuildError(f"sha256 mismatch: metadata={expected_sha} actual={actual_sha}")

    model_major = metadata.get("major_version")
    if expected_major is None:
        expected_major = package_major_version()
    if expected_major is None:
        warn(f"Expected major_version unknown; skipped its check (metadata={model_major}).")
        return
    if model_major != expected_major:
        raise BuildError(
            f"major_version mismatch: metadata={model_major} expected={expected_major}"
        )
    info(f"metadata OK (sha256 matched, major_version={model_major})")


def shape_args(onnx: Path, batch_size: int) -> list[str]:
    """Return trtexec shape options matching the node's optimization profile.

    The node uses min=1 and opt=max=batch_size on the batch dimension of every input. trtexec
    needs the full shape of every input for that, so the other dimensions are read from the ONNX.
    """
    try:
        import onnx as onnx_lib
    except ImportError:
        if batch_size == 1:
            # trtexec sets every dynamic dimension to 1 when no shapes are given, which equals
            # the node's profile (min=opt=max=1) for batch_size 1.
            warn("Python 'onnx' module not found; letting trtexec set the batch dimension to 1.")
            return []
        raise BuildError("Python 'onnx' module is required for --batch-size > 1 (pip install onnx)")

    graph = onnx_lib.load(str(onnx), load_external_data=False).graph
    initializers = {initializer.name for initializer in graph.initializer}
    min_shapes = []
    max_shapes = []
    for graph_input in graph.input:
        if graph_input.name in initializers:
            continue
        rest = []
        for dim in graph_input.type.tensor_type.shape.dim[1:]:
            if not dim.HasField("dim_value"):
                raise BuildError(
                    f"Input '{graph_input.name}' has a dynamic non-batch dimension; "
                    "cannot build the optimization profile"
                )
            rest.append(str(dim.dim_value))
        min_shapes.append(f"{graph_input.name}:" + "x".join(["1", *rest]))
        max_shapes.append(f"{graph_input.name}:" + "x".join([str(batch_size), *rest]))
    return [
        "--minShapes=" + ",".join(min_shapes),
        "--optShapes=" + ",".join(max_shapes),
        "--maxShapes=" + ",".join(max_shapes),
    ]


def build(args: argparse.Namespace) -> Path:
    onnx = args.onnx.resolve()
    if not onnx.is_file():
        raise BuildError(f"ONNX not found: {onnx}")
    if onnx.suffix != ".onnx":
        raise BuildError(f"ONNX path must end with .onnx: {onnx}")

    output = args.output or engine_path(onnx, args.batch_size, args.precision)
    if output.exists() and not args.force:
        raise BuildError(f"Engine already exists: {output} (use --force to overwrite)")

    trtexec = find_trtexec(args.trtexec)
    plugins = find_plugins(args.plugins, args.no_plugins)
    if not args.skip_metadata_check:
        check_metadata(onnx, args.major_version)
    shapes = shape_args(onnx, args.batch_size)

    # Write to a temporary file first so a failed build never leaves a broken engine for the node.
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(f"{output.name}.tmp.{os.getpid()}")
    cmd = [
        str(trtexec),
        f"--onnx={onnx}",
        f"--saveEngine={tmp_output}",
        f"--memPoolSize=workspace:{args.workspace_mib}M",
        "--maxAuxStreams=0",
        "--skipInference",
        *shapes,
    ]
    if args.precision == "fp16":
        cmd.append("--fp16")
    if plugins is not None:
        cmd.append(f"--dynamicPlugins={plugins}")

    info("Running: " + " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            raise BuildError(f"trtexec failed with exit code {result.returncode}")
        if not tmp_output.is_file() or tmp_output.stat().st_size == 0:
            raise BuildError("trtexec did not produce an engine")
        tmp_output.replace(output)
    finally:
        tmp_output.unlink(missing_ok=True)
    return output


def main() -> int:
    args = parse_args()
    try:
        output = build(args)
    except BuildError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("[ERROR] Interrupted", file=sys.stderr)
        return 130
    info(f"Engine written: {output}")
    info(
        f"Use it with model.precision={args.precision}, batch_size={args.batch_size} "
        "and the same ONNX path."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
