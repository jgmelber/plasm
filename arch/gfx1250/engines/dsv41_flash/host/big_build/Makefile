# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# _big blobs (big_build.sh) and their CPU checks. CPU only.
CXX = $(shell command -v clang++ || echo /opt/rocm/llvm/bin/clang++)
test:
	CHECK=1 ./build.sh
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror ../../../../tests/dsv41_flash/test_top_exchange_big.cpp -o xchg_big_test
	./xchg_big_test
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -DBIG_BASE=0u ../../../../tests/dsv41_flash/test_top_exchange_big.cpp -o xchg_big_mutant
	! ./xchg_big_mutant > /dev/null
	@echo BIG_BUILD_OK
