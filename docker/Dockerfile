# Out-of-tree engine image: stock radiance + the relic architecture plugin.
#
# The plugin builds against the installed headers and cmake package INSIDE the stock image, so no
# full radiance rebuild is needed. Pin the engine tag: the loader pins the ABI version and the
# layout fingerprint exactly (core/plugin/loader.cpp), so a plugin built against one radiance and
# served by another is refused loudly rather than mis-serving.
#
#   docker build -t <you>/radiance:2.10.1-relic .
#
# Only relic_bf16.so is needed to serve Relic-Y2K-20B-Chat; it claims ("relic", "") i.e. bf16.
# There is deliberately no quantised leg -- see README.md "Limitations" for why plain IQ8R cannot
# serve this model (hidden_size 4480 is not a multiple of the 256-wide IQ8R scale group).

ARG ENGINE_TAG=2.10.1
FROM stilldeadcode/radiance:${ENGINE_TAG} AS engine

FROM debian:bookworm-slim AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
COPY --from=engine /opt/radiance/include /opt/radiance/include
COPY --from=engine /opt/radiance/lib /opt/radiance/lib
COPY . /src
RUN cmake -S /src -B /build -G Ninja -DCMAKE_PREFIX_PATH=/opt/radiance \
    && ninja -C /build -k 0

FROM stilldeadcode/radiance:${ENGINE_TAG}
COPY --from=build /build/radiance_home/architectures/relic_bf16.so \
                 /opt/radiance/share/radiance/architectures/
