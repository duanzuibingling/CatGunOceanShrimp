FROM abc-local:formal21-final2b-c09-r06 AS aboriginal
FROM aboriginal
COPY --from=aboriginal /app/contest_submission.py /app/contest_submission_ab.py
COPY cfix/ /app/cfix/
COPY contest_submission.py /app/contest_submission.py
LABEL org.opencontainers.image.title="ABC: original formal21 A/B + audited C" org.opencontainers.image.version="abbase-cfix-20261130-r07"
