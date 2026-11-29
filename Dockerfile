# pyamcos explainer image: uvicorn serves the static page and the API (explainer/app.py).
#
# Deploy target is the Raspberry Pi (64-bit kernel, 32-bit userspace, old Docker): NEVER build on
# the Pi. Cross-build arm64 in WSL2 with deploy\build-arm64.bat and ship the tar (deploy/SETUP.md),
# as fit-service does. The Pi runs the arm64 image with seccomp=unconfined (compose.yml).
#
# Contract with the volatility-auth stack: listen on 8000 (compose `expose` + the docker nginx
# upstream pyamcos:8000). No auth here: Authelia protects cos.volatility.fit at the edge.
#
# Two stages: the Cython backward pass has to be compiled, and the runtime stays toolchain-free.

# syntax=docker/dockerfile:1

# ---- Stage 1: compile pyamcos.cos_core for the TARGET arch (arm64, emulated) ----
FROM python:3.13-slim AS pybuild
WORKDIR /build
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy cython setuptools
COPY setup.py ./
COPY pyamcos/cos_core.pyx ./pyamcos/
RUN python setup.py build_ext --inplace          # -> pyamcos/cos_core.<abi>.so

# ---- Stage 2: slim runtime ----
FROM python:3.13-slim AS runtime
WORKDIR /app
# numpy/scipy/fastapi/uvicorn: all prebuilt aarch64 wheels, no compiler needed here.
RUN pip install --no-cache-dir numpy scipy fastapi uvicorn
COPY pyamcos/ ./pyamcos/
COPY --from=pybuild /build/pyamcos/cos_core*.so ./pyamcos/
COPY explainer/ ./explainer/

# The compiled pass is required (no fallback): fail the build here, not at the first request.
RUN python -c "import pyamcos.cos_core, explainer.app; print('pyamcos + explainer import ok')"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER nobody
EXPOSE 8000
CMD ["uvicorn", "explainer.app:app", "--host", "0.0.0.0", "--port", "8000"]
