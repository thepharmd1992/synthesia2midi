import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "synthesia2midi"
ENTRYPOINT = PACKAGE_ROOT / "run.py"


WORKER = """
import sys
from pathlib import Path

from synthesia2midi.single_instance import SingleInstanceGuard

guard = SingleInstanceGuard(Path(sys.argv[1]))
if not guard.acquire():
    print("blocked", flush=True)
    raise SystemExit(0)

print("acquired", flush=True)
sys.stdin.readline()
guard.release()
"""


DEFAULT_LOCK_WORKER = """
import sys

from synthesia2midi.single_instance import SingleInstanceGuard

guard = SingleInstanceGuard()
assert guard.acquire()
print("acquired", flush=True)
sys.stdin.readline()
guard.release()
"""


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    return env


def _run_contender(lock_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", WORKER, str(lock_path)],
        cwd=ROOT,
        env=_worker_env(),
        input="\n",
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )


def _start_holder(lock_path: Path) -> subprocess.Popen[str]:
    holder = subprocess.Popen(
        [sys.executable, "-c", WORKER, str(lock_path)],
        cwd=ROOT,
        env=_worker_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "acquired"
    return holder


def _release_holder(holder: subprocess.Popen[str]) -> None:
    if holder.poll() is None:
        assert holder.stdin is not None
        holder.stdin.write("\n")
        holder.stdin.flush()
    holder.wait(timeout=10)


def test_single_instance_guard_rejects_a_concurrent_process_then_recovers(tmp_path):
    lock_path = tmp_path / "instance.lock"
    first = _start_holder(lock_path)

    try:
        duplicate = _run_contender(lock_path)
        assert duplicate.returncode == 0, duplicate.stdout + duplicate.stderr
        assert duplicate.stdout.strip() == "blocked"
    finally:
        _release_holder(first)

    later_launch = _run_contender(lock_path)
    assert later_launch.returncode == 0, later_launch.stdout + later_launch.stderr
    assert later_launch.stdout.strip() == "acquired"


def test_operating_system_releases_lock_after_holder_is_terminated(tmp_path):
    lock_path = tmp_path / "terminated-instance.lock"
    holder = _start_holder(lock_path)

    holder.terminate()
    holder.wait(timeout=10)

    later_launch = _run_contender(lock_path)
    assert later_launch.returncode == 0, later_launch.stdout + later_launch.stderr
    assert later_launch.stdout.strip() == "acquired"


def test_duplicate_entrypoint_exits_before_creating_a_run_log(tmp_path):
    isolated_temp = tmp_path / "temp"
    isolated_temp.mkdir()
    log_dir = tmp_path / "logs"
    env = _worker_env()
    env.update(
        {
            "TEMP": str(isolated_temp),
            "TMP": str(isolated_temp),
            "TMPDIR": str(isolated_temp),
            "QT_QPA_PLATFORM": "offscreen",
            "SYNTHESIA2MIDI_LOG_DIR": str(log_dir),
        }
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", DEFAULT_LOCK_WORKER],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "acquired"
        duplicate = subprocess.run(
            [sys.executable, str(ENTRYPOINT)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert duplicate.returncode == 0, duplicate.stdout + duplicate.stderr
        assert not log_dir.exists()
    finally:
        _release_holder(holder)


def test_entrypoint_acquires_guard_before_logging_and_qt_imports():
    source = ENTRYPOINT.read_text(encoding="utf-8")

    guard_import = source.index(
        "from synthesia2midi.single_instance import SingleInstanceGuard"
    )
    guard_acquire = source.index("_instance_guard.acquire()")
    logging_import = source.index(
        "from synthesia2midi.core.logging_config import LoggingConfig"
    )
    qt_import = source.index("from PySide6.QtWidgets import QApplication")

    assert guard_import < guard_acquire < logging_import < qt_import
