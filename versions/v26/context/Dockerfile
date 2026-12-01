ARG BASE=docker.m.daocloud.io/library/python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
FROM ${BASE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN --mount=type=bind,source=wheels,target=/build/wheels,readonly \
    --mount=type=bind,source=requirements.lock,target=/build/requirements.lock,readonly \
    printf '%s\n' '72b7a1a33c48f3195efeb044111b34ae684b1e640bb6495c832443b798601cd5  /build/wheels/libgomp1_14.2.0-19_amd64.deb' | sha256sum -c - && \
    dpkg -i /build/wheels/libgomp1_14.2.0-19_amd64.deb && \
    python -m pip --disable-pip-version-check install --no-cache-dir --no-index --no-compile --require-hashes --find-links=/build/wheels -r /build/requirements.lock && \
    find /usr/local/lib/python3.12/site-packages/numpy /usr/local/lib/python3.12/site-packages/scipy -type d -name tests -prune -exec rm -rf '{}' + && \
    python -B -c 'import numpy, scipy, lightgbm, contest_harness; assert (numpy.__version__,scipy.__version__,lightgbm.__version__) == ("1.26.4", "1.15.3", "4.6.0")'
WORKDIR /app
COPY app/ /app/
RUN mkdir -p /workspace /model /previous /state && python -B -c 'import contest_submission'
ARG GATE_POLICY=model_decision
ENV ABC_GATE_POLICY=$GATE_POLICY
RUN case "$ABC_GATE_POLICY" in model_decision|verified_metric_fallback) ;; *) exit 1 ;; esac
LABEL org.opencontainers.image.title="ABC Devkit v4r3 Harness" \
      org.opencontainers.image.version="v4r3-20261130" \
      org.abc.gate-policy="$GATE_POLICY" \
      org.opencontainers.image.description="Source and dependencies only; use SDK round-local releases and verified mounted parents."
ENTRYPOINT ["python", "/app/harness.py"]
CMD []
