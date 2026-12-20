import pytest

from kernelbench.eval import _is_compile_lock_error


@pytest.mark.parametrize(
    "msg",
    [
        "error: 'block_size' was not declared in this scope",
        "error: invalid blockIdx.x access",
        "error: undeclared identifier 'blockDim'",
        "deadlock detected in kernel launch",
        "clock() call failed during compilation",
        "operation blocked on stream",
    ],
)
def test_non_lock_compile_errors_do_not_match(msg):
    assert not _is_compile_lock_error(RuntimeError(msg))


@pytest.mark.parametrize(
    "msg",
    [
        "Failed to acquire lock file /tmp/torch_extensions/lock",
        "PermissionError: file lock unavailable",
        "fcntl.flock failed: Resource temporarily unavailable",
        "Error acquiring lockfile during build",
        "FileNotFoundError: [Errno 2] No such file or directory: '/tmp/build/lock'",
        "Build directory is locked by another process",
        "Could not acquire lock: timeout",
    ],
)
def test_real_lock_and_missing_file_errors_match(msg):
    assert _is_compile_lock_error(RuntimeError(msg))
