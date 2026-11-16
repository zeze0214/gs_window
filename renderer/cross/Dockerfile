# Cross-build image for the Rubik Pi 3 (aarch64, Ubuntu 24.04 on the board; glibc here is older, so binaries run there).
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN dpkg --add-architecture arm64 && \
    sed -i 's/^deb http/deb [arch=amd64] http/' /etc/apt/sources.list && \
    printf 'deb [arch=arm64] http://ports.ubuntu.com/ubuntu-ports jammy main universe\ndeb [arch=arm64] http://ports.ubuntu.com/ubuntu-ports jammy-updates main universe\n' > /etc/apt/sources.list.d/arm64.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends cmake make pkg-config g++-aarch64-linux-gnu libsdl2-dev:arm64 libgles-dev:arm64 libegl-dev:arm64 libgbm-dev:arm64 libdrm-dev:arm64 && \
    rm -rf /var/lib/apt/lists/*
