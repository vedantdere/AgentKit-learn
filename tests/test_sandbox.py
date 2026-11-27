import os
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest
from test_tools import request

from aklearn.sandbox import DockerMathExecutor, read_sandbox_weights


def write_weights(path, **overrides):
    arrays = {
        "coef_0": np.ones((2, 2)),
        "coef_1": np.ones((2, 1)),
        "intercept_0": np.zeros(2),
        "intercept_1": np.zeros(1),
    }
    arrays.update(overrides)
    np.savez(path, **arrays)


def test_archive_validation_before_loading(tmp_path):
    path = tmp_path / "weights.npz"
    write_weights(path)
    assert read_sandbox_weights(path, request().weights).parameter_count == 9
    for bad in (np.ones((1, 1)), np.ones((2, 2), dtype=object), np.full((2, 2), np.nan)):
        write_weights(path, coef_0=bad)
        with pytest.raises(ValueError):
            read_sandbox_weights(path, request().weights)
    write_weights(path, unexpected=np.zeros(1))
    with pytest.raises(ValueError, match="members"):
        read_sandbox_weights(path, request().weights)
    link = tmp_path / "link.npz"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular"):
        read_sandbox_weights(link, request().weights)


def test_missing_docker_never_executes_on_host():
    with (
        patch("aklearn.sandbox.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="host execution is disabled"),
    ):
        DockerMathExecutor().execute(request().weights, "raise Exception('never run')")


def test_docker_isolation_flags():
    command = DockerMathExecutor()._command("docker", "test", Path("/tmp/input"))
    for flag in (
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--memory=512m",
        "--user=65534:65534",
        "--cpus=1",
    ):
        assert flag in command
    assert "type=bind,src=/tmp/input,dst=/input,readonly" in command
    assert not any("docker.sock" in arg for arg in command)
    assert command[-3:] == ["python", "-I", "/input/runner.py"]


def test_docker_transport_and_cleanup_without_running_code(tmp_path):
    class Stream(BytesIO):
        def read1(self, size):
            return self.read(size)

    class Process:
        stdout = Stream(b"computed\n\nAKLEARN_DONE\n")

        def poll(self):
            return None

        def kill(self):
            pass

        def wait(self):
            return 0

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[1] == "exec":
            stream = BytesIO()
            write_weights(stream)
            return SimpleNamespace(returncode=0, stdout=stream.getvalue())
        return SimpleNamespace(returncode=0)

    with (
        patch("aklearn.sandbox.shutil.which", return_value="docker"),
        patch("aklearn.sandbox.subprocess.Popen", return_value=Process()) as launch,
        patch("aklearn.sandbox.subprocess.run", side_effect=run),
    ):
        weights, stdout = DockerMathExecutor().execute(request().weights, "print('computed')")
    assert weights.coefs[0].sum() == 4
    assert stdout == "computed\n"
    assert commands[-1][1:3] == ["rm", "-f"]
    assert "aklearn-math:local" in launch.call_args.args[0]


@pytest.mark.skipif(
    os.environ.get("AKLEARN_TEST_DOCKER") != "1",
    reason="Set AKLEARN_TEST_DOCKER=1 after building the Docker math image.",
)
def test_real_docker_math_execution_and_restrictions():
    executor = DockerMathExecutor(timeout=20)
    weights, stdout = executor.execute(
        request().weights, "coefs[0][:] = np.eye(2); intercepts[0][:] = 2; print('ok')"
    )
    np.testing.assert_array_equal(weights.coefs[0], np.eye(2))
    assert stdout.strip() == "ok"
    with pytest.raises(TimeoutError):
        DockerMathExecutor(timeout=2).execute(request().weights, "while True: pass")
    with pytest.raises(ValueError):
        executor.execute(request().weights, "coefs[0][:] = np.nan")
    with pytest.raises(ValueError):
        DockerMathExecutor(max_output_bytes=100).execute(request().weights, "print('x'*10000)")
    weights, stdout = executor.execute(
        request().weights,
        "import os; assert 'ANTHROPIC_API_KEY' not in os.environ; "
        "assert not os.path.exists('/var/run/docker.sock'); "
        "assert not os.path.exists('/Users'); print('isolated')",
    )
    assert stdout.strip() == "isolated"


def test_forged_npy_shape_rejected_before_allocation(tmp_path):
    path = tmp_path / "forged.npz"
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f8", "fortran_order": False, "shape": (10**12, 10**12)}
    )
    with ZipFile(path, "w") as archive:
        archive.writestr("coef_0.npy", header.getvalue())
        for name, value in {
            "coef_1": np.ones((2, 1)),
            "intercept_0": np.zeros(2),
            "intercept_1": np.zeros(1),
        }.items():
            stream = BytesIO()
            np.save(stream, value, allow_pickle=False)
            archive.writestr(name + ".npy", stream.getvalue())
    with pytest.raises(ValueError, match="shape or dtype"):
        read_sandbox_weights(path, request().weights)
