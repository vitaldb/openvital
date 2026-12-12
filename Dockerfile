# Stage 1: build the wheel (the Rust core of the filters as openvital._core)
FROM rust:1-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --break-system-packages maturin
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY openvital ./openvital
COPY rust/Cargo.toml rust/Cargo.lock ./rust/
COPY rust/crates ./rust/crates
RUN maturin build --release -o /wheels

# Stage 2: the filter server. No compiler, no scipy / torch / tensorflow.
FROM python:3.11-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

ENV AWS_LWA_PORT=3000
ENV AWS_LWA_READINESS_CHECK_PATH=/

WORKDIR /app

COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

EXPOSE 3000

CMD ["python", "-m", "openvital"]
