import subprocess
import signal
from contextlib import contextmanager
import time
import os


def launch(shell_path, cuda_id, output, policy="uniad"):
    os.makedirs(output, exist_ok=True)
    with open(os.path.join(output, 'output.txt'), 'w') as f:
        process = subprocess.Popen(
            ["bash", shell_path, cuda_id, output, policy], stdout=f, stderr=f, start_new_session=True
        )
    return process


def stop_policy(process):
    """Reap the dedicated policy process group, including blocked FIFO readers."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def check_alive(process, tolerant=100):
    try:
        rc = process.wait(timeout=tolerant)
    except subprocess.TimeoutExpired:
        stop_policy(process)
        raise TimeoutError("Policy did not finish. Check output.txt.") from None
    if rc:
        raise RuntimeError(f"Policy exited with code {rc}. Check output.txt.")
    print("Driving policy completed.")


@contextmanager
def policy_io(process):
    """Bound blocking FIFO operations in the Linux simulator CLI main thread."""
    if process is None:
        yield
        return
    timeout = float(os.environ.get("LATTE_POLICY_TIMEOUT", "180"))
    if not 0 < timeout < float("inf"):
        raise ValueError("LATTE_POLICY_TIMEOUT must be finite and positive")
    deadline = time.monotonic() + timeout

    def check(signum=None, frame=None):
        rc = process.poll()
        if rc is not None:
            raise RuntimeError(f"Policy exited before sending a plan (code {rc}). Check output.txt.")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for the policy. Check output.txt.")

    check()
    previous = signal.signal(signal.SIGALRM, check)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0, 1.0)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
