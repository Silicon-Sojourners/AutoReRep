"""Large, bounded checkpoint returns on local PyTorch only. No model or GPU requests."""

import json
from io import BytesIO

import numpy as np
import pytest

from autorerep.openlab import sandbox


def test_receive_uses_bounded_reads(monkeypatch):
    class Stream(BytesIO):
        def read(self, size):
            assert 0 < size <= 256 * 1024
            return super().read(size)

    packet = b"small survey"
    assert sandbox._read_packet(Stream(packet), sandbox.MAX_PROJECT_OUTPUT) == packet
    monkeypatch.setattr(sandbox, "MAX_HEADER", 5)
    assert sandbox._read_packet(Stream(packet), len(packet) - 6) == packet
    with pytest.raises(sandbox.SandboxError):
        sandbox._read_packet(Stream(packet + b"?"), len(packet) - 6)


def wire(**arrays):
    fields = {key: (val.dtype.str, val.shape) for key, val in arrays.items()}
    return json.dumps({"fields": fields}).encode() + b"\n" + b"".join(v.tobytes() for v in arrays.values())


def test_host_enforces_packed_state_and_combined_limits(monkeypatch):
    assert sandbox.MAX_PROJECT_OUTPUT == 256 * 1024**2
    assert sandbox.MAX_OUTPUT == 32 * 1024**2
    monkeypatch.setattr(sandbox, "MAX_PROJECT_OUTPUT", 12)
    monkeypatch.setattr(sandbox, "MAX_OUTPUT", 8)
    state = np.arange(9, dtype=np.uint8)
    fields = np.ones(3, dtype=np.uint8)
    packet = wire(state_bytes=state, state_fields=fields)
    with pytest.raises(sandbox.SandboxError):
        sandbox._response(packet)
    observed = sandbox._response(packet, project_state=True)
    np.testing.assert_array_equal(observed["state_bytes"], state)
    np.testing.assert_array_equal(observed["state_fields"], fields)
    assert not observed["state_bytes"].flags.writeable
    for invalid in (
        packet + b"?",
        wire(large=state),
        wire(state_bytes=state.astype(np.int8)),
        wire(state_bytes=state.reshape(3, 3)),
        wire(x=state[:5], y=state[:4]),
        wire(state_bytes=fields, score=np.array(np.nan)),
    ):
        with pytest.raises(sandbox.SandboxError):
            sandbox._response(invalid, project_state=True)


@pytest.mark.parametrize("resources", [{}, {"location": "ssh", "host": "lab", "torch": True}])
def test_project_state_never_sent_remote_or_to_non_torch(monkeypatch, resources):
    monkeypatch.setattr(sandbox, "_endpoint", lambda *_: pytest.fail("unexpected Docker connection"))
    with pytest.raises(sandbox.SandboxError, match="本机 PyTorch"):
        sandbox.execute("pass", {}, 0, resources=resources, project_state=True)


def test_local_torch_oversized_state_round_trip():
    resources = {"torch": True, "memory_mb": 2048, "timeout": 100}
    if not sandbox.status(resources)["available"]:
        pytest.skip("Local PyTorch image is not available")
    script = """
def experiment(data,seed):
    size = seed*1024**2
    state = np.broadcast_to(np.uint8(13), (size,)) if seed>256 else np.full(size,13,dtype=np.uint8)
    return {"score":1.25,"state_bytes":state}
"""
    with pytest.raises(sandbox.SandboxError, match="32 MiB"):
        sandbox.execute(script, {}, 33, resources=resources)
    result = sandbox.execute(script, {}, 33, resources=resources, project_state=True)
    assert result["score"] == 1.25
    assert result["state_bytes"].shape == (33 * 1024**2,)
    assert result["state_bytes"].sum() == 13 * 33 * 1024**2
    with pytest.raises(sandbox.SandboxError, match="256 MiB"):
        sandbox.execute(script, {}, 257, resources=resources, project_state=True)
