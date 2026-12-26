#!/bin/sh
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Fail if an object file needs any external symbol not defined by the objects that follow it
# (freestanding check: no libc). Usage: nm_clean.sh OBJ [PROVIDER.o ...]
obj=$1
shift
need=$(nm -u "$obj" | awk '{print $2}' | sort)
have=""
for p in "$@"; do have="$have $(nm --defined-only "$p" | awk '{print $3}' | tr '\n' ' ')"; done
bad=""
for s in $need; do
    case " $have " in *" $s "*) ;; *) bad="$bad $s" ;; esac
done
if [ -n "$bad" ]; then
    echo "$obj needs external symbols:$bad"
    exit 1
fi
