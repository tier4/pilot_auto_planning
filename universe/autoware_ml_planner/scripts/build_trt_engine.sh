#!/usr/bin/env bash
# Build the TensorRT engine for autoware_ml_planner with trtexec, without building/running the node.
#
# The engine is built with the same settings as the node (src/inference/utils.cpp: setup_engine,
# autoware_tensorrt_common::TrtCommon) and saved under the name the node looks for, so the node
# loads it at startup instead of rebuilding:
#   <onnx dir>/<onnx stem>_batch<batch_size>_<precision>.engine
#
# Build on the target machine: the engine only loads with the same TensorRT version and GPU.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<EOF
Usage: $(basename "$0") --onnx <path/to/model.onnx> [options]

Options:
  --onnx PATH            ONNX model (base_model_directory/onnx_model_filename). Required.
  --precision P          fp32 | fp16 (model.precision). Default: fp32
  --batch-size N         batch_size parameter. Default: 1
  --plugins PATH         TensorRT plugin library (plugins_path). Default: autoware_tensorrt_plugins
                         from the sourced ROS workspace if found, otherwise none.
  --no-plugins           Do not load any plugin library.
  --output PATH          Engine output path. Default: the path the node looks for (next to the ONNX).
  --trtexec PATH         trtexec binary. Default: trtexec in PATH, else /usr/src/tensorrt/bin/trtexec
  --workspace-mib N      Workspace memory pool in MiB. Default: 1024 (same as the node)
  --major-version N      Expected metadata.json major_version. Default: ML_PLANNER_WEIGHT_MAJOR_VERSION
                         from this package's CMakeLists.txt when available, otherwise not checked.
  --skip-metadata-check  Skip the metadata.json sha256 / major_version check.
  --force                Overwrite an existing engine.
  -h, --help             Show this help.
EOF
}

die() {
    echo "[ERROR] $*" >&2
    exit 1
}
info() { echo "[INFO] $*"; }
warn() { echo "[WARN] $*" >&2; }

onnx=""
precision="fp32"
batch_size=1
plugins=""
plugins_set=false
no_plugins=false
output=""
trtexec_bin=""
workspace_mib=1024
major_version=""
skip_metadata_check=false
force=false

while [[ $# -gt 0 ]]; do
    case "$1" in
    --onnx)
        onnx="${2:?}"
        shift 2
        ;;
    --precision)
        precision="${2:?}"
        shift 2
        ;;
    --batch-size)
        batch_size="${2:?}"
        shift 2
        ;;
    --plugins)
        plugins="${2:?}"
        plugins_set=true
        shift 2
        ;;
    --no-plugins)
        no_plugins=true
        shift
        ;;
    --output)
        output="${2:?}"
        shift 2
        ;;
    --trtexec)
        trtexec_bin="${2:?}"
        shift 2
        ;;
    --workspace-mib)
        workspace_mib="${2:?}"
        shift 2
        ;;
    --major-version)
        major_version="${2:?}"
        shift 2
        ;;
    --skip-metadata-check)
        skip_metadata_check=true
        shift
        ;;
    --force)
        force=true
        shift
        ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        die "Unknown argument: $1"
        ;;
    esac
done

# ---- validate arguments -------------------------------------------------------------------------
[[ -n $onnx ]] || {
    usage >&2
    die "--onnx is required"
}
[[ -f $onnx ]] || die "ONNX not found: $onnx"
[[ $onnx == *.onnx ]] || die "ONNX path must end with .onnx: $onnx"
[[ $precision == fp32 || $precision == fp16 ]] || die "--precision must be fp32 or fp16"
[[ $batch_size =~ ^[1-9][0-9]*$ ]] || die "--batch-size must be a positive integer"
[[ $workspace_mib =~ ^[1-9][0-9]*$ ]] || die "--workspace-mib must be a positive integer"

onnx="$(realpath "$onnx")"
onnx_dir="$(dirname "$onnx")"
onnx_stem="$(basename "$onnx" .onnx)"
[[ -n $output ]] || output="${onnx_dir}/${onnx_stem}_batch${batch_size}_${precision}.engine"

if [[ -e $output && $force == false ]]; then
    die "Engine already exists: $output (use --force to overwrite)"
fi

# ---- trtexec ------------------------------------------------------------------------------------
if [[ -z $trtexec_bin ]]; then
    if command -v trtexec >/dev/null 2>&1; then
        trtexec_bin="$(command -v trtexec)"
    elif [[ -x /usr/src/tensorrt/bin/trtexec ]]; then
        trtexec_bin=/usr/src/tensorrt/bin/trtexec
    else
        die "trtexec not found. Pass --trtexec or add it to PATH."
    fi
fi
[[ -x $trtexec_bin ]] || die "trtexec is not executable: $trtexec_bin"

# ---- plugins ------------------------------------------------------------------------------------
if [[ $no_plugins == true ]]; then
    plugins=""
elif [[ $plugins_set == false ]]; then
    if command -v ros2 >/dev/null 2>&1 &&
        prefix="$(ros2 pkg prefix autoware_tensorrt_plugins 2>/dev/null)"; then
        candidate="${prefix}/share/autoware_tensorrt_plugins/plugins/libautoware_tensorrt_plugins.so"
        [[ -f $candidate ]] && plugins="$candidate"
    fi
    [[ -n $plugins ]] || warn "autoware_tensorrt_plugins not found; building without plugins."
fi
[[ -z $plugins || -f $plugins ]] || die "Plugin library not found: $plugins"

# ---- metadata.json check (same as the node does before building) -------------------------------
json_get() {
    # json_get <file> <key>: print a top-level value of a JSON file.
    python3 -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2]); print("" if v is None else v)' "$1" "$2"
}

if [[ $skip_metadata_check == false ]]; then
    metadata="${onnx_dir}/metadata.json"
    [[ -f $metadata ]] || die "metadata.json not found next to the ONNX: $metadata (use --skip-metadata-check to skip)"

    expected_sha="$(json_get "$metadata" onnx_sha256)"
    [[ -n $expected_sha ]] || die "onnx_sha256 is missing in $metadata"
    info "Verifying sha256 of $onnx ..."
    actual_sha="$(sha256sum "$onnx" | awk '{print $1}')"
    [[ $actual_sha == "$expected_sha" ]] ||
        die "sha256 mismatch: metadata=$expected_sha actual=$actual_sha"

    if [[ -z $major_version && -f ${SCRIPT_DIR}/../CMakeLists.txt ]]; then
        major_version="$(sed -n 's/^ *set(ML_PLANNER_WEIGHT_MAJOR_VERSION \([0-9]\+\)).*/\1/p' \
            "${SCRIPT_DIR}/../CMakeLists.txt" | head -n1)"
    fi
    model_major="$(json_get "$metadata" major_version)"
    if [[ -n $major_version ]]; then
        [[ $model_major == "$major_version" ]] ||
            die "major_version mismatch: metadata=$model_major expected=$major_version"
        info "metadata OK (sha256 matched, major_version=$model_major)"
    else
        warn "Expected major_version unknown; skipped the major_version check (metadata=$model_major)."
    fi
fi

# ---- optimization profile ----------------------------------------------------------------------
# The node uses min=1, opt=max=batch_size on the batch dimension of every input.
shape_args=()
if python3 -c 'import onnx' >/dev/null 2>&1; then
    mapfile -t shape_args < <(
        python3 - "$onnx" "$batch_size" <<'PY'
import sys
import onnx

model = onnx.load(sys.argv[1], load_external_data=False)
batch = int(sys.argv[2])
initializers = {i.name for i in model.graph.initializer}
min_shapes, max_shapes = [], []
for inp in model.graph.input:
    if inp.name in initializers:
        continue
    dims = list(inp.type.tensor_type.shape.dim)
    rest = []
    for d in dims[1:]:
        if not d.HasField("dim_value"):
            sys.exit(f"input '{inp.name}' has a dynamic non-batch dimension; cannot build a profile")
        rest.append(str(d.dim_value))
    min_shapes.append(f"{inp.name}:" + "x".join(["1", *rest]))
    max_shapes.append(f"{inp.name}:" + "x".join([str(batch), *rest]))
print("--minShapes=" + ",".join(min_shapes))
print("--optShapes=" + ",".join(max_shapes))
print("--maxShapes=" + ",".join(max_shapes))
PY
    ) || die "Failed to read input shapes from the ONNX"
elif [[ $batch_size -eq 1 ]]; then
    # trtexec sets every dynamic dimension to 1 when no shapes are given, which equals the node's
    # profile (min=opt=max=1) for batch_size 1.
    warn "python3 'onnx' module not found; letting trtexec set the batch dimension to 1."
else
    die "python3 'onnx' module is required for --batch-size > 1 (pip install onnx)."
fi

# ---- build --------------------------------------------------------------------------------------
# Write to a temporary file first so a failed build never leaves a broken engine for the node.
mkdir -p "$(dirname "$output")"
tmp_output="${output}.tmp.$$"
cmd=(
    "$trtexec_bin"
    "--onnx=$onnx"
    "--saveEngine=$tmp_output"
    "--memPoolSize=workspace:${workspace_mib}M"
    "--maxAuxStreams=0"
    "--skipInference"
    "${shape_args[@]}"
)
[[ $precision == fp16 ]] && cmd+=("--fp16")
[[ -n $plugins ]] && cmd+=("--dynamicPlugins=$plugins")

trap 'rm -f "$tmp_output"' EXIT

info "Running: ${cmd[*]}"
"${cmd[@]}"
[[ -s $tmp_output ]] || die "trtexec did not produce an engine"
mv -f "$tmp_output" "$output"
trap - EXIT

info "Engine written: $output"
info "Use it with model.precision=$precision, batch_size=$batch_size and the same ONNX path."
