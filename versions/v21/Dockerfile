FROM driftpilot:sdk-v25
LABEL org.opencontainers.image.title="DriftPilot ABC local research candidate"
LABEL org.opencontainers.image.version="r3-20261126"
LABEL org.opencontainers.image.description="A rare3x + B sqrt + unchanged v25 C NumPy tree; local research only"
COPY contest_submission.py /app/contest_submission.py
COPY np_tree.py /app/np_tree.py
ENTRYPOINT ["python","/app/harness.py"]
CMD []

