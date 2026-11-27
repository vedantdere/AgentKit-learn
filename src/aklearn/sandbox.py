"""Docker-only mathematical Python execution. Never evaluates agent code on the host."""

import os
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .tools import validate_weights
from .weights import WeightSnapshot

RUNNER = """import numpy as np
with np.load("/input/weights.npz", allow_pickle=False) as archive:
    coefs = [archive[f"coef_{i}"].copy() for i in range(int(archive["layers"]))]
    intercepts = [archive[f"intercept_{i}"].copy() for i in range(len(coefs))]
namespace = {"np": np, "coefs": coefs, "intercepts": intercepts}
with open("/input/program.py", encoding="utf-8") as program:
    exec(compile(program.read(), "agent_math.py", "exec"), namespace)
np.savez("/output/weights.npz",
    **{f"coef_{i}": value for i, value in enumerate(namespace["coefs"])},
    **{f"intercept_{i}": value for i, value in enumerate(namespace["intercepts"])})
print("\\nAKLEARN_DONE", flush=True)
import time
time.sleep(600)  # Keep bounded tmpfs mounted until the host retrieves the checkpoint.
"""


def read_sandbox_weights(path, reference):
    """Validate archive members and NPY headers before allocating returned arrays."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("The Python runtime did not return a regular checkpoint file.")
    expected = {
        **{f"coef_{i}": w for i, w in enumerate(reference.coefs)},
        **{f"intercept_{i}": b for i, b in enumerate(reference.intercepts)},
    }
    limit = sum(w.nbytes for w in expected.values()) + 65536 * len(expected)
    if path.stat().st_size > limit:
        raise ValueError("Sandbox checkpoint exceeds the expected size.")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(f"{name}.npy" for name in expected):
            raise ValueError("Sandbox checkpoint has unexpected members.")
        if sum(item.file_size for item in archive.infolist()) > limit:
            raise ValueError("Sandbox checkpoint expands beyond the expected size.")
        for name, weight in expected.items():
            with archive.open(name + ".npy") as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(member)
                else:
                    raise ValueError("Unsupported NPY format.")
                if shape != weight.shape or dtype != weight.dtype or dtype.hasobject:
                    raise ValueError("Sandbox array shape or dtype changed.")
    with np.load(path, allow_pickle=False) as archive:
        weights = WeightSnapshot(
            tuple(archive[f"coef_{i}"] for i in range(len(reference.coefs))),
            tuple(archive[f"intercept_{i}"] for i in range(len(reference.intercepts))),
        )
    return validate_weights(weights, reference)


class DockerMathExecutor:
    """Execute inside an existing local math image; never pulls images implicitly.

    The container sees only temporary input tensors/code and an output directory.
    Docker remains a security boundary with a shared kernel, not a universal sandbox.
    """

    def __init__(self, *, image="aklearn-math:local", timeout=10, max_output_bytes=16384):
        if not isinstance(image, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_./:@-]{0,200}", image
        ):
            raise ValueError("Invalid Docker math image name.")
        if timeout <= 0 or max_output_bytes < 1:
            raise ValueError("Python timeout and output limit must be positive.")
        self.image = image
        self.timeout = timeout
        self.max_output_bytes = max_output_bytes

    def _command(self, docker, name, inputs):
        # Output stays on bounded in-memory tmpfs, not a writable host mount.
        return [
            docker,
            "run",
            "--rm",
            "--name",
            name,
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=32",
            "--memory=512m",
            "--memory-swap=512m",
            "--cpus=1",
            "--log-driver=none",
            "--user=65534:65534",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=16m",
            "--tmpfs=/output:rw,noexec,nosuid,size=32m,mode=1777",
            "--mount",
            f"type=bind,src={inputs},dst=/input,readonly",
            "--workdir=/output",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
            self.image,
            "python",
            "-I",
            "/input/runner.py",
        ]

    def execute(self, weights, code):
        docker = shutil.which("docker")
        if docker is None:
            raise RuntimeError("Docker is required for execute_python; host execution is disabled.")
        name = "aklearn-math-" + uuid.uuid4().hex
        with TemporaryDirectory(prefix="aklearn-math-") as directory:
            root = Path(directory)
            inputs = root / "input"
            inputs.mkdir()
            os.chmod(root, 0o755)
            os.chmod(inputs, 0o755)
            (inputs / "program.py").write_text(code, encoding="utf-8")
            (inputs / "runner.py").write_text(RUNNER, encoding="utf-8")
            np.savez(
                inputs / "weights.npz",
                layers=np.asarray(len(weights.coefs)),
                **{f"coef_{i}": w for i, w in enumerate(weights.coefs)},
                **{f"intercept_{i}": b for i, b in enumerate(weights.intercepts)},
            )
            for path in inputs.iterdir():
                path.chmod(0o444)
            process = None
            thread = None
            captured = bytearray()
            overflow = threading.Event()
            finished = threading.Event()
            try:
                process = subprocess.Popen(
                    self._command(docker, name, inputs),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )

                def collect():
                    while True:
                        chunk = process.stdout.read1(4096)
                        if not chunk:
                            finished.set()
                            return
                        if len(captured) + len(chunk) > self.max_output_bytes:
                            overflow.set()
                            process.kill()
                            finished.set()
                            return
                        captured.extend(chunk)
                        if b"\nAKLEARN_DONE\n" in captured:
                            finished.set()
                            return

                thread = threading.Thread(target=collect, daemon=True)
                thread.start()
                if not finished.wait(timeout=self.timeout):
                    raise TimeoutError("Docker Python execution timed out.")
                if overflow.is_set():
                    raise ValueError("Docker Python output exceeded the output budget.")
                if b"\nAKLEARN_DONE\n" not in captured:
                    raise RuntimeError(
                        "Docker Python execution failed. Build/check the math image and supplied code."
                    )
                # docker cp does not support tmpfs. A trusted reader inside the running
                # container streams a bounded regular file; agent code never runs on the host.
                limit = sum(w.nbytes for w in (*weights.coefs, *weights.intercepts)) + 65536 * (
                    len(weights.coefs) + len(weights.intercepts)
                )
                reader = (
                    "import os, stat, sys; "
                    "fd = os.open('/output/weights.npz', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK); "
                    "assert stat.S_ISREG(os.fstat(fd).st_mode); "
                    f"assert os.fstat(fd).st_size <= {limit}; "
                    f"data = os.fdopen(fd, 'rb').read({limit + 1}); "
                    f"assert len(data) <= {limit}; sys.stdout.buffer.write(data)"
                )
                result = subprocess.run(
                    [docker, "exec", name, "python", "-I", "-c", reader],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )
                if result.returncode or len(result.stdout) > limit:
                    raise RuntimeError("Could not retrieve the Python checkpoint.")
                output = root / "weights.npz"
                output.write_bytes(result.stdout)
                return read_sandbox_weights(output, weights), captured.decode(
                    "utf-8", errors="replace"
                ).replace("\nAKLEARN_DONE\n", "")
            finally:
                if process is not None:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    subprocess.run(
                        [docker, "rm", "-f", name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                    )
                    if thread is not None:
                        thread.join(timeout=2)
                    process.stdout.close()
