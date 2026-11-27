#!/usr/bin/env bash
# 一键构建 + 运行全部可执行文件: 4 个 gtest 单测 + 主程序 ModelDeployTensorRT
#
# 用法:
#   ./scripts/run_all.sh                    # 默认模型 build/model.onnx
#   ./scripts/run_all.sh /path/to/model.onnx
#
# 说明:
#   - 4 个单测经 ctest 运行; LLMDEPLOY_ONNX_MODEL 传入模型路径后,
#     test_ModelDeployTensorRT 会跑真机端到端推理, 未设置则该测试自动跳过
#   - 主程序单张图片推理用同一个模型路径
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build"
MODEL="${1:-$BUILD_DIR/model.onnx}"

[ -f "$MODEL" ] || { echo "model not found: $MODEL (用法: $0 <onnx路径>)" >&2; exit 1; }

echo "==== build ===="
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo "==== ctest ===="
LLMDEPLOY_ONNX_MODEL="$MODEL" ctest --test-dir "$BUILD_DIR" --output-on-failure

echo "==== run ModelDeployTensorRT ===="
exec "$BUILD_DIR/ModelDeployTensorRT" "$MODEL"
