# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU unit tests for serving/http_epoll.asm TCP listener and byte-order encoding."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

SERVING_DIR = Path(__file__).resolve().parent

HARNESS_C = r"""
#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

extern long plasm_http_listen_tcp(uint16_t port, uint16_t *out_bound_port);
extern long plasm_sys_close(int fd);

static void check_connect(uint16_t port) {
    int cfd = socket(AF_INET, SOCK_STREAM, 0);
    assert(cfd >= 0);
    struct sockaddr_in dst;
    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(port);
    dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(connect(cfd, (struct sockaddr *)&dst, sizeof(dst)) == 0);
    close(cfd);
}

int main(void) {
    /* 1. Ephemeral port bind: verify ntohs(sin_port) matches libc getsockname(). */
    uint16_t port0 = 0;
    long fd0 = plasm_http_listen_tcp(0, &port0);
    assert(fd0 >= 0);
    assert(port0 != 0);

    struct sockaddr_in sin;
    socklen_t slen = sizeof(sin);
    memset(&sin, 0, sizeof(sin));
    assert(getsockname((int)fd0, (struct sockaddr *)&sin, &slen) == 0);
    assert(ntohs(sin.sin_port) == port0);
    check_connect(port0);
    assert(plasm_sys_close((int)fd0) == 0);

    /* 2. Explicit non-zero port with distinct bytes: verify htons(port) + ntohs(). */
    uint16_t explicit_port = 0;
    long fd1 = -1;
    for (uint16_t p = 41234; p < 41334; p++) {
        if ((p >> 8) == (p & 0xFF)) continue;
        uint16_t got = 0;
        fd1 = plasm_http_listen_tcp(p, &got);
        if (fd1 >= 0) {
            explicit_port = p;
            assert(got == p);
            break;
        }
    }
    assert(fd1 >= 0 && explicit_port != 0);

    memset(&sin, 0, sizeof(sin));
    slen = sizeof(sin);
    assert(getsockname((int)fd1, (struct sockaddr *)&sin, &slen) == 0);
    assert(ntohs(sin.sin_port) == explicit_port);
    check_connect(explicit_port);
    assert(plasm_sys_close((int)fd1) == 0);

    printf("HTTP_EPOLL_CPU_PASS port0=%u explicit=%u\n", port0, explicit_port);
    return 0;
}
"""


def test_http_epoll_listen_and_canonical_encoding():
    nasm = shutil.which("nasm")
    gcc = shutil.which("gcc")
    if not nasm or not gcc:
        pytest.skip("nasm and gcc required")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        obj = td / "http_epoll.o"
        subprocess.run(
            [
                nasm,
                "-f",
                "elf64",
                "-Wall",
                "-Werror",
                "-w-unknown-warning",
                "-w-reloc-rel",
                "-w-reloc-abs",
                f"-I{SERVING_DIR}/",
                str(SERVING_DIR / "http_epoll.asm"),
                "-o",
                str(obj),
            ],
            check=True,
        )

        # Verify zero undefined libc symbols.
        nm = subprocess.run(["nm", "-u", str(obj)], check=True, capture_output=True, text=True)
        assert nm.stdout.strip() == "", f"unexpected undefined symbols:\n{nm.stdout}"

        # Verify canonical ror ax, 8 encoding (66 c1 c8 08) and no xchg al, ah (86 c4 / 86 e0).
        dis = subprocess.run(["objdump", "-d", str(obj)], check=True, capture_output=True, text=True)
        assert "xchg" not in dis.stdout, f"unexpected xchg instruction:\n{dis.stdout}"
        assert dis.stdout.count("66 c1 c8 08") == 2, f"expected two ror ax, 8 encodings:\n{dis.stdout}"

        c_path = td / "test_http_epoll.c"
        bin_path = td / "test_http_epoll"
        c_path.write_text(HARNESS_C)
        subprocess.run(
            [
                gcc,
                "-O2",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-no-pie",
                "-Wl,-z,noexecstack",
                str(c_path),
                str(obj),
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        res = subprocess.run([str(bin_path)], capture_output=True, text=True)  # noqa: PLW1510
        assert res.returncode == 0, f"rc={res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "HTTP_EPOLL_CPU_PASS" in res.stdout
