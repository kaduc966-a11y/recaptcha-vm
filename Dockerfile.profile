# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=recaptcha-v8-base:latest
FROM ${BASE_IMAGE}

ARG PROFILE=mac

COPY --chown=nonroot:nonroot window/profiles/${PROFILE}.json /app/window/profiles/${PROFILE}.json
ENV RC_PROFILE=${PROFILE}
