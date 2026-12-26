# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# AgentX client as the InferenceX dashboard installs it for Ergo (agentx-harness 1.0.14, Python 3.11), see serve/AGENTX.md
FROM python:3.11-slim
RUN pip install --no-cache-dir "datasets>=4.7.0" "agentx-harness==1.0.14" "pyarrow==26.0.1" && agentx --help > /dev/null
