"""POSIX main-thread deadlines around synchronous SDK RPCs (Linux image).

An interrupted RPC has unknown host state. Never retry it, reuse its stream,
or fabricate a model receipt. The host owns timeout retention and final ACK.
"""
from contextlib import contextmanager
import os
import math
import signal
import threading
import time
from contest_harness.errors import HarnessError


# Only the single-round executable opts in. Do not kill a caller embedding the SDK.
cli_process=False

@contextmanager
def process_window(end):
    if not cli_process:
        yield; return
    left=end-time.monotonic()
    if not math.isfinite(left) or left<=0: os._exit(124)
    # Independent of SIGALRM used by individual SDK calls. A blocked OS pipe
    # releases the GIL. Keep this daemon armed across SDK.fail/stdio flushing on
    # exception; a healthy ACK and an orderly return disarm it.
    timer=threading.Timer(left,os._exit,args=(124,)); timer.daemon=True; timer.start()
    try: yield
    except BaseException: raise
    else: timer.cancel()


def check(end, phase):
    if not math.isfinite(end) or time.monotonic() >= end:
        raise HarnessError('C_ROUND_DEADLINE', phase)


@contextmanager
def rpc_window(end, phase):
    check(end, phase)
    if (threading.current_thread() is not threading.main_thread() or not hasattr(signal, 'setitimer')
            or signal.getitimer(signal.ITIMER_REAL) != (0., 0.)):
        raise HarnessError('C_DEADLINE_TIMER_UNAVAILABLE', phase)
    def expired(signum, frame):
        if cli_process: os._exit(124)  # RPC may have emitted only half a frame.
        raise HarnessError('C_ROUND_DEADLINE', phase)
    old = signal.signal(signal.SIGALRM, expired)
    try:
        left = end - time.monotonic()
        if left <= 0: expired(None, None)
        signal.setitimer(signal.ITIMER_REAL, left)
        yield
        # Also handle an SDK that returns after expiry without a delivered signal.
        if cli_process and time.monotonic()>=end: os._exit(124)
        check(end, phase)
    except (BrokenPipeError, OSError):
        if cli_process: os._exit(125)  # Broken protocol stream: no second frame.
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, old)
