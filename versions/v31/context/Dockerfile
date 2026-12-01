FROM driftpilot:sdk-final2b AS original_b
COPY prepare_b_runtime.py /tmp/prepare_b_runtime.py
RUN python -B /tmp/prepare_b_runtime.py
FROM abc-teammate:devkit-v4-submit-20261129
COPY --from=original_b /opt/v16/ /opt/v16/
COPY app/ /app/
RUN python -B -c "import contest_submission, fit_worker, b_numeric; assert contest_submission.TASKS == ('classification','regression')"
LABEL org.opencontainers.image.title="ABC: formal v21 A / final2b v16 B / R4 C09" org.opencontainers.image.version="20261130-r06"
