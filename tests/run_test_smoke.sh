#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

TESTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SMOKE_TIMEOUT=${SMOKE_TIMEOUT:-300}
# CI sets REPORTS_DIR so the smoke run also emits JUnit XML for the job
# summary; unset locally the script just prints.
REPORTS_DIR="${REPORTS_DIR:-}"

# xunit1 puts file/line on every <testcase>, so the PR check can annotate the
# failing line instead of a class-level line 0.
SMOKE_JUNIT_ARGS=()
if [ -n "${REPORTS_DIR}" ]; then
    mkdir -p "${REPORTS_DIR}"
    SMOKE_JUNIT_ARGS+=(-o junit_family=xunit1)
fi

cd "${TESTS_DIR}"

printf '%s\n' '[smoke] 加速器初始化'
# This test resolves ds_config.json relative to the accelerator directory.
(
    cd accelerator
    ACCEL_PYTEST_ARGS=()
    if [ -n "${REPORTS_DIR}" ]; then
        ACCEL_PYTEST_ARGS+=("${SMOKE_JUNIT_ARGS[@]}" --junitxml="${REPORTS_DIR}/run_test_smoke_accelerator.xml")
    fi
    pytest --timeout="${SMOKE_TIMEOUT}" ${ACCEL_PYTEST_ARGS[@]+"${ACCEL_PYTEST_ARGS[@]}"} ./
)

printf '%s\n' '[smoke] 核心配置、运行时、分布式、检查点和编译'
SMOKE_PYTEST_ARGS=()
if [ -n "${REPORTS_DIR}" ]; then
    SMOKE_PYTEST_ARGS+=("${SMOKE_JUNIT_ARGS[@]}" --junitxml="${REPORTS_DIR}/run_test_smoke.xml")
fi
pytest --timeout="${SMOKE_TIMEOUT}" \
    ${SMOKE_PYTEST_ARGS[@]+"${SMOKE_PYTEST_ARGS[@]}"} \
    ./unit/runtime/test_ds_config_model.py \
    ./unit/runtime/zero/test_zero_config.py \
    ./unit/runtime/pipe/test_pipe_schedule.py \
    ./unit/compile/test_inductor_aot_kwargs.py \
    ./unit/module_inject/test_tp_plan_converter.py \
    ./unit/runtime/test_ds_initialize.py::TestNoOptim \
    ./unit/comm/test_dist.py::TestInit \
    ./unit/checkpoint/test_latest_checkpoint.py \
    ./torch_compile/test_deepcompile_z3_release.py::TestDeepCompileZ3ReleaseStorage::test_storage_resized_to_zero_after_release_single_use

