"""C round diagnostics; no signal, alarm, kill, timeout or watchdog."""
from contextlib import contextmanager
import os
import stat
import time

cli_process = False
_origin = 0.
_phase = 'startup'
_logfd = None


def _open_log():
    # stderr may be a full pipe. Open a *separate* nonblocking description;
    # changing fd 2 flags would affect worker/SDK writes. Diagnostics are best effort.
    try:
        if not (stat.S_ISFIFO(os.fstat(2).st_mode) or stat.S_ISREG(os.fstat(2).st_mode)):
            return None
        return os.open('/proc/self/fd/2', os.O_WRONLY | os.O_APPEND | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return None


def mark(phase, end, event='begin'):
    global _phase
    _phase = phase
    if cli_process and _logfd is not None:
        try:
            now = time.monotonic()
            os.write(_logfd, ('C_TIMING phase=%s event=%s elapsed=%.3f left=%.3f\n' %
                              (phase, event, now-_origin, end-now)).encode('ascii'))
        except OSError:
            pass


@contextmanager
def process_window(end):
    """Telemetry only. The host owns the process lifetime, even if a reply is slow."""
    global _logfd, _origin
    if not cli_process:
        yield
        return
    _origin=time.monotonic(); _logfd=_open_log()
    try:
        mark('round_start',end)
        yield
    finally:
        if _logfd is not None:
            os.close(_logfd); _logfd=None


@contextmanager
def rpc_window(end, phase):
    # In-flight requests are never replayed or interrupted by a timer.
    # Genuine SDK errors (e.g. an actual closed host pipe) must still propagate.
    mark(phase,end)
    yield
    mark(phase,end,'received')
