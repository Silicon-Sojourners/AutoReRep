"""Numerical wire format and end-to-end isolation tests. No model requests."""
import io
import json
import subprocess

import numpy as np
import pytest

from autorerep.openlab import sandbox as sb


def test_request_transmits_only_numeric_data_and_explicit_source():
    header, raw = sb._request("def experiment(data, seed): ...", {"x": [[1, 2]]}, 17).split(b"\n", 1)
    assert json.loads(header) == {"code": "def experiment(data, seed): ...", "seed": 17}
    with np.load(io.BytesIO(raw), allow_pickle=False) as packet:
        assert packet.files == ["x"]
        np.testing.assert_array_equal(packet["x"], [[1, 2]])
    for inputs in ({"x": object()}, {"x": [np.nan]}, {"x": [1j]}, {"../x": [1]}):
        with pytest.raises(sb.SandboxError):
            sb.execute("pass", inputs, 17)


@pytest.mark.parametrize("raw", [
    b'{"fields":{"x":["|O",[1]]}}\nmalformed',
    b'{"fields":{"x":["<f8",[1234567890]]}}\n',
    b'{"fields":{"x":["<f8",[-1]]}}\n',
    b'{"fields":{"x":["<f8",[]]}}\n' + np.float64(np.nan).tobytes(),
    b'{"fields":{"x":["|u1",[]]}}\n12',
    b'{"fields":{"x":["<f8",[5]]}}\nshort',
    b'{"fields":{"../bad":["|u1",[]]}}\n1',
    b'{"fields":{}}\n',
    b'{"fields":[]}\n',
    b'not an array response',
])
def test_untrusted_output_is_not_deserialized(raw):
    with pytest.raises(sb.SandboxError):
        sb._response(raw)


def test_remote_or_missing_docker_never_executes_source(monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "ssh://remote-server")
    assert not sb.status()["available"]
    with pytest.raises(sb.SandboxError, match="本机"):
        sb.execute("pass", {}, 0)

    def unavailable(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "check_output", unavailable)
    assert not sb.status()["available"]
    with pytest.raises(sb.SandboxError, match="Docker"):
        sb.execute("pass", {}, 0)


@pytest.fixture(scope="module")
def runtime():
    state = sb.status()
    if not state["available"]:
        pytest.skip(state["detail"])


def test_real_regression_and_reproducible_arrays(runtime):
    x = np.random.default_rng(7).normal(size=(300, 3))
    result = sb.execute("""
from sklearn.linear_model import LinearRegression
from scipy.spatial.distance import pdist
def experiment(data, seed):
    x = data['x']
    y = x @ np.array([1.,-.5,.25])
    print("Do not contaminate raw output")
    return {'weights': LinearRegression().fit(x,y).coef_,
            'distance': pdist(x[:2]), 'seed': seed,
            'sample': np.random.default_rng(seed).normal(size=6)}
""", {"x": x}, 77)
    np.testing.assert_allclose(result["weights"], [1, -.5, .25])
    np.testing.assert_allclose(result["distance"], [np.linalg.norm(x[0]-x[1])])
    np.testing.assert_allclose(result["sample"], np.random.default_rng(77).normal(size=6))
    assert result["seed"].shape == () and result["seed"].item() == 77


def test_real_local_isolation_and_disposable_storage(runtime, monkeypatch):
    monkeypatch.setenv("AUTOREREP_TEST_SECRET", "never passed through")
    probe = """
import os, socket
from pathlib import Path
def experiment(data, seed):
    test = Path('/tmp/session')
    fresh = not test.exists()
    test.write_text('ephemeral')
    flags = {
        'nonroot': os.getuid() != 0,
        'readonly': bool(os.statvfs('/').f_flag & os.ST_RDONLY),
        'isolated': [n for i,n in socket.if_nameindex()] == ['lo'],
        'fresh': fresh,
        'nocreds': 'AUTOREREP_TEST_SECRET' not in os.environ and 'DEEPSEEK_API_KEY' not in os.environ,
        'nodocker': not Path('/var/run/docker.sock').exists(),
    }
    # Linux cgroup v2 exposes exact resource accounting files.
    root = Path('/sys/fs/cgroup')
    if (root/'cpu.max').exists():
        q, p = map(int, (root/'cpu.max').read_text().split())
        flags['cpu'] = q/p <= 2
        flags['memory'] = int((root/'memory.max').read_text()) <= 1536*1024*1024
        flags['processes'] = int((root/'pids.max').read_text()) <= 64
    return flags
"""
    for _ in range(2):
        flags = sb.execute(probe, {}, 17)
        assert all(flags.values()), flags


def test_unseen_labels_are_absent_from_installed_libraries(runtime):
    flags = sb.execute("""
from sklearn import datasets
from pathlib import Path
import scipy
def experiment(data, seed):
    missing = {}
    for name in ('digits', 'wine', 'iris', 'breast_cancer', 'diabetes'):
        try:
            getattr(datasets, 'load_' + name)()
        except FileNotFoundError:
            missing[name] = True
    missing['arff'] = not (Path(scipy.__file__).parent/'io/arff/tests/data/iris.arff').exists()
    return missing
""", {}, 11)
    assert set(flags) == {"digits", "wine", "iris", "breast_cancer", "diabetes", "arff"}
    assert all(flags.values())


def test_failure_is_actionable_and_timeout_does_not_reuse_process(runtime):
    with pytest.raises(sb.SandboxError, match=r"experiment.py:2 KeyError.*feature"):
        sb.execute("def experiment(data, seed):\n    return {'p':data['feature']}", {}, 0)
    with pytest.raises(sb.SandboxError, match="finite"):
        sb.execute("def experiment(data, seed): return {'p':np.inf}", {}, 0)
    with pytest.raises(sb.SandboxError, match="超时"):
        sb.execute("def experiment(data, seed):\n    while True: pass", {}, 0, timeout=1)
    assert sb.execute("def experiment(data, seed): return {'ok': True}", {}, 0)["ok"]
