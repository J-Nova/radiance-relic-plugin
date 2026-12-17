# radiance-relic-plugin -- out-of-tree architecture plugin for GeneralReasoning/Relic-Y2K-20B-Chat.
#
# Relic-Y2K-20B-Chat is a Qwen3-family dense 20B with a HYBRID attention schedule: every 5th layer
# (4, 9, ... 49) is `full_attention` rotating at rope_theta (1e6), the other 40 are
# `sliding_attention` with a 1024-token window rotating at rope_local_base_freq (1e4). Both bases
# are required; using one for every layer loads without error and produces wrong outputs.
#
# Builds against an installed radiance prefix (the stock stilldeadcode/radiance image ships one at
# /opt/radiance). An out-of-tree repo has no access to radiance's build tree, so the prefix is the
# only seam:
#
#   cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/path/to/radiance/prefix
#   ninja -C build -k 0
#
# The module lands in build/radiance_home/architectures/. Serve it with the plugin home AHEAD of the
# installation, because RADIANCE_HOME is a colon-separated search path and the first hit wins:
#
#   RADIANCE_HOME=$PWD/build/radiance_home:/path/to/radiance/prefix/share/radiance radiance ...
#
# The plugin's ABI version and layout fingerprint are pinned exactly by the loader, so this must be
# built against the SAME radiance version that serves it.
cmake_minimum_required(VERSION 3.21)
project(radiance_relic_plugin LANGUAGES CXX)

find_package(radiance REQUIRED)
rad_plugin_defaults()

add_subdirectory(arch/relic_bf16)
