#!/usr/bin/env bash
# The out-of-tree gate for this repo: prove the plugin builds and registers WITHOUT radiance's
# build tree, which is the only thing that makes it out-of-tree.
#
# radiance's own `ctest -L oot` (tests/oot_plugins.sh) walks radiance's arch/*/ and so cannot see a
# third-party repo; it compares the standalone .so against the one built in-tree. Checks 1-4 below
# are the portable subset, and they are the ones that catch the failures that actually matter:
#
#   1. a standalone configure + build against an INSTALLED prefix only
#   2. the .so exports the whole required surface
#   3. the engine REGISTERS the claim, from a home that is not radiance's
#   4. rad-convert resolves --arch <id> and declares the graph against a real checkpoint
#
# Usage:
#   tests/oot.sh <radiance-prefix> [checkpoint-or-mock-dir]
#
# The prefix is an installed radiance (the stock stilldeadcode/radiance image ships one at
# /opt/radiance). No GPU is touched: HIP_VISIBLE_DEVICES=-1 forces the host backend, so this is
# safe to run on a serving host and needs no lock.
set -euo pipefail

PREFIX=${1:?usage: tests/oot.sh <radiance-prefix> [checkpoint]}
CKPT=${2:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$HERE/build
export HIP_VISIBLE_DEVICES=-1
export RADIANCE_HOME=$BUILD/radiance_home:$PREFIX/share/radiance
BIN=$PREFIX/bin

echo "== 1. standalone configure + build against the installed prefix"
rm -rf "$BUILD"
cmake -S "$HERE" -B "$BUILD" -G Ninja -DCMAKE_PREFIX_PATH="$PREFIX" >/dev/null
ninja -C "$BUILD" -k 0 >/dev/null
SO=$BUILD/radiance_home/architectures/relic_bf16.so
test -f "$SO" || { echo "FAIL: no .so produced" >&2; exit 1; }
echo "   built $SO"

echo "== 2. the plugin links nothing of radiance and exports the full surface"
if ldd "$SO" 2>/dev/null | grep -qi radi; then
    echo "FAIL: the .so links a radiance library; an arch plugin must be self-contained" >&2
    exit 1
fi
for sym in rad_plugin_abi_version rad_plugin_abi_layout rad_plugin_info \
           rad_arch_declare rad_arch_step rad_arch_id rad_arch_quant; do
    nm -D --defined-only "$SO" 2>/dev/null | grep -q " $sym\$" \
        || { echo "FAIL: missing export $sym" >&2; exit 1; }
done
echo "   all exports present, nothing linked"

echo "== 3. the engine registers the claim from an out-of-tree home"
OUT=$("$BIN/rad-info" --plugins 2>&1)
echo "$OUT" | grep -q 'relic_bf16' \
    || { echo "FAIL: relic_bf16 not registered" >&2; echo "$OUT" >&2; exit 1; }
echo "$OUT" | grep -q 'relic @ (unquantised)' \
    || { echo "FAIL: the claim (relic, \"\") is not registered" >&2; exit 1; }
echo "   $(echo "$OUT" | grep -m1 'relic_bf16' | sed 's/^ *//')"

if [ -n "$CKPT" ]; then
    echo "== 4. rad-convert declares the graph with --arch relic"
    # --arch is MANDATORY: the checkpoint's model_type is "qwen3", which the engine would turn into
    # the id "qwen3" -- an id already claimed in-tree by qwen3_embed, whose entry would win by load
    # order and serve a causal LM with a retrieval-shaped plugin.
    "$BIN/rad-convert" "$CKPT" --arch relic --plan-only -o /tmp/relic-oot-plan.rad 2>&1 \
        | tee /tmp/relic-oot-plan.log
    grep -q 'I arch     relic' /tmp/relic-oot-plan.log \
        || { echo "FAIL: the container was not claimed as relic" >&2; exit 1; }
    grep -q 'I plan ' /tmp/relic-oot-plan.log \
        || { echo "FAIL: the graph did not declare" >&2; exit 1; }
    echo "   declared against $CKPT"
else
    echo "== 4. skipped (no checkpoint given)"
    echo "   a mock avoids the 38 GB download:"
    echo "     python3 $HERE/tools/mkrelicmock.py -o /tmp/relicmock --layers 7 --hidden 256 --ffn 512 --vocab 4096"
    echo "     tests/oot.sh $PREFIX /tmp/relicmock"
fi

echo "PASS"
