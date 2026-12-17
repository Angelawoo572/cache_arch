"""Lossless sequential gem5 logs for the larger batches on Sacramento."""

import os
import subprocess
from contextlib import ExitStack, contextmanager

import numpy as np

STREAMS = ("outcomes", "head_wait", "ml_levels", "demands", "fills", "rob_head")


def read_trace(path, dtype):
    if path.is_file():
        return np.memmap(path, dtype=dtype, mode="r")
    raw = subprocess.check_output(["zstd", "-qdc", str(path) + ".zst"])
    return np.frombuffer(raw, dtype=dtype)


@contextmanager
def writer(path):
    # The simulator opens a stream only after restoring the checkpoint. Hold
    # a writer until it exits, including in the failure-before-open case.
    os.mkfifo(path, 0o600)
    try:
        with path.open("rb+", buffering=0) as hold, open(str(path) + ".zst", "xb") as target:
            with path.open("rb", buffering=0) as inp:
                proc = subprocess.Popen(
                    ["zstd", "-q3c", "--single-thread"], stdin=inp, stdout=target
                )
            try:
                yield
            finally:
                hold.close()
                if proc.wait():
                    raise RuntimeError(f"Compression failed for {path}")
    finally:
        path.unlink()


@contextmanager
def compressed_logs(folder, *, include_hold=False):
    folder.mkdir(exist_ok=True)
    with ExitStack() as stack:
        streams = (*STREAMS, "hold") if include_hold else STREAMS
        for name in streams:
            stack.enter_context(writer(folder / (name + ".bin")))
        yield
