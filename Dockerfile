# syntax=docker/dockerfile:1.7
# v3 pure-HTTP server image. Build with:
#   docker build --build-arg PROFILE=mac -t recaptcha-v8:mac .
# or build the profile-less base used by Dockerfile.profile:
#   docker build --target base -t recaptcha-v8-base:amd64 .
FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    clang \
    cmake \
    git \
    libclang-dev \
    nasm \
    pkg-config \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY window-vm/Cargo.toml window-vm/Cargo.lock window-vm/rust-toolchain.toml ./window-vm/
COPY window-vm/src ./window-vm/src

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/window-vm/target \
    CARGO_PROFILE_RELEASE_LTO=thin \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    cargo build --release --locked --manifest-path window-vm/Cargo.toml --bin window-vm \
  && install -D -m 0755 window-vm/target/release/window-vm /out/window-vm

FROM gcr.io/distroless/cc-debian12:nonroot AS base

WORKDIR /app

ENV RC_LISTEN=0.0.0.0:8080 \
    RC_CONCURRENCY=2

COPY --from=builder /out/window-vm /app/window-vm

USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/app/window-vm", "--server"]

FROM base AS profile

ARG PROFILE=mac

COPY --chown=nonroot:nonroot window/profiles/${PROFILE}.json /app/window/profiles/${PROFILE}.json
ENV RC_PROFILE=${PROFILE}
