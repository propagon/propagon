"""propagon.hil: trained receivers as C code and ONNX files."""
import subprocess

import numpy as np
import pytest

from propagon.hil import NativeReceiver, export_c, export_onnx, native
from propagon.link import Carrier, NeuralReceiver, SharedChannel, load_receiver, slot_grid
from propagon.link import nn

needs_c = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")


def slot(n_rx, seed=0, n_rb=6):
    rng = np.random.default_rng(seed)
    sg = slot_grid(Carrier(n_rb=n_rb, scs_khz=30), SharedChannel(), slot=0)
    y = rng.normal(size=(2, n_rx, 12 * n_rb, 14))
    return (y[0] + 1j * y[1]) / np.sqrt(2), sg


def small(stages=1, separable=False, norm="grid"):
    return NeuralReceiver(2, "16qam", 8, ((1, 1), (2, 2)), norm=norm, separable=separable, stages=stages, rng=3)


@needs_c
@pytest.mark.parametrize("receiver", [small(), small(2), small(separable=True), small(norm="channels")],
                         ids=["plain", "two-stages", "separable", "channels"])
def test_the_c_code_gives_the_same_numbers(receiver, tmp_path):
    y, sg = slot(receiver.n_rx)
    a, b = receiver.llr(y, sg, 0.1), NativeReceiver(receiver, threads=2).llr(y, sg, 0.1)
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-3 * np.abs(a).max()
    paths = export_c(receiver, tmp_path, "my_rx")
    assert [p.name for p in paths] == ["my_rx.h", "my_rx.c", "my_rx_check.c"]
    program = tmp_path / "check"
    flags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"]
    subprocess.run([native.compiler(), *flags, "-o", program, paths[1], paths[2], "-lm"], check=True)
    r = subprocess.run([program], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


@needs_c
@pytest.mark.parametrize("scheme", ["qpsk", "64qam"])
def test_the_receivers_that_come_with_propagon(scheme):
    receiver = load_receiver(scheme)
    y, sg = slot(receiver.n_rx, 1, 4)
    a, b = receiver.llr(y, sg, 0.05), NativeReceiver(receiver).llr(y, sg, 0.05)
    assert np.abs(a - b).max() < 1e-3 * np.abs(a).max()


@needs_c
def test_a_network_of_your_own(tmp_path):
    net = nn.Sequential([nn.Conv2D(3, 5, (3, 3), rng=np.random.default_rng(1)), nn.ReLU(),
                        nn.Conv2D(5, 2, (3, 3), rng=np.random.default_rng(2))])
    paths = export_c(net, tmp_path, "net")
    program = tmp_path / "check"
    subprocess.run([native.compiler(), "-std=c99", "-O2", "-o", program, paths[1], paths[2], "-lm"], check=True)
    assert subprocess.run([program], capture_output=True).returncode == 0


def test_the_code_is_complete_without_a_compiler(tmp_path):
    paths = export_c(small(), tmp_path)
    text = paths[1].read_text()
    assert "Powered by JuliaSpace LLC" in text and "propagon_rx_llr" in paths[0].read_text()
    assert "#include <Python.h>" not in text
    with pytest.raises(ValueError, match="identifier"):
        export_c(small(), tmp_path, "my-receiver")


@pytest.mark.parametrize("receiver", [small(), small(2, True)], ids=["plain", "two-stages"])
def test_onnx(receiver, tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    s = ort.InferenceSession(str(export_onnx(receiver, tmp_path / "rx.onnx")), providers=["CPUExecutionProvider"])
    y, sg = slot(2)
    f, _ = receiver.features(y, sg, 0.1)
    a = receiver.logits(f)
    b = s.run(None, {"features": f.astype(np.float32)[None]})[0][0]
    assert np.abs(a - b).max() < 1e-3 * np.abs(a).max()
