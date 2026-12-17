import json

import pytest
import torch
from fastapi.testclient import TestClient

from tenet.app.server import create_app
from tenet.cli.main import main
from tenet.engine import devices
from tenet.engine.load import default_dtype, pick_device


@pytest.fixture
def hardware(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"Test GPU {i}")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (100 - i, 200 + i))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i: 10 + i)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(devices, "_chip_name", lambda: "Test chip")
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 300, raising=False)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 20, raising=False)
    monkeypatch.setattr(devices.platform, "processor", lambda: "Test CPU")
    monkeypatch.setattr(devices.os, "sysconf", {"SC_PHYS_PAGES": 3, "SC_PAGE_SIZE": 4}.__getitem__)


def test_inventory(hardware):
    assert devices.list_devices() == [
        dict(id="cuda:0", type="cuda", name="Test GPU 0", total_bytes=200, free_bytes=100, allocated_bytes=10),
        dict(id="cuda:1", type="cuda", name="Test GPU 1", total_bytes=201, free_bytes=99, allocated_bytes=11),
        dict(id="mps", type="mps", name="Test chip", total_bytes=300, free_bytes=None, allocated_bytes=20),
        dict(id="cpu", type="cpu", name="Test CPU", total_bytes=12, free_bytes=None, allocated_bytes=None),
    ]


def test_failed_probes_are_independent(hardware, monkeypatch):
    def failed(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(torch.cuda, "mem_get_info", failed)
    monkeypatch.setattr(torch.cuda, "get_device_name", failed)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", failed)
    monkeypatch.setattr(devices, "_chip_name", failed)
    monkeypatch.setattr(devices.os, "sysconf", failed)
    first, second, mps, cpu = devices.list_devices()
    for gpu in (first, second):
        assert gpu["total_bytes"] is gpu["free_bytes"] is gpu["name"] is None
        assert gpu["allocated_bytes"] is not None
    assert mps["name"] is mps["free_bytes"] is mps["allocated_bytes"] is None
    assert mps["total_bytes"] == 300
    assert cpu["total_bytes"] is None


def test_selection_and_unavailable(hardware, monkeypatch, capsys):
    assert pick_device("cuda:1") == torch.device("cuda:1")
    assert str(pick_device("auto")) == devices.auto_device() == "cuda:0"
    for index in (2, 256):
        assert main(["extract", "--device", f"cuda:{index}", "--json"]) == 5
        error = json.loads(capsys.readouterr().out)["error"]
        assert error["code"] == "unavailable"
        for name in (f"cuda:{index}", "cuda:0 (Test GPU 0)", "cuda:1 (Test GPU 1)"):
            assert name in error["message"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert str(pick_device("auto")) == devices.auto_device() == "mps"
    with pytest.raises(devices.DeviceUnavailable, match="CUDA"):
        pick_device("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert str(pick_device("auto")) == devices.auto_device() == "cpu"
    assert main(["extract", "--device", "mps", "--json"]) == 5


def test_indexed_precision_uses_selected_gpu(monkeypatch):
    from contextlib import contextmanager

    active = []

    @contextmanager
    def on_device(index):
        active.append(index)
        yield
        active.pop()

    monkeypatch.setattr(torch.cuda, "device", on_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: active == [1])
    assert default_dtype(torch.device("cuda:1")) == torch.bfloat16
    with pytest.raises(RuntimeError, match="bf16"):
        default_dtype(torch.device("cuda:0"))


def test_route_is_live_and_doctor_exposes_inventory(hardware, tmp_path, monkeypatch, capsys):
    client = TestClient(create_app(tmp_path), base_url="http://localhost")
    response = client.get("/api/devices")
    assert response.status_code == 200
    assert response.json() == {"auto": "cuda:0", "devices": devices.list_devices()}
    assert client.get("/api/health").json()["device"] == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    expected = {"auto": "mps", "devices": devices.list_devices()}
    assert client.get("/api/devices").json() == expected
    assert client.get("/api/health").json()["device"] == "mps"
    assert main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["data"]
    assert report["devices"] == {"cpu": True, "mps": True, "cuda": False}
    assert report["device_inventory"] == expected["devices"]
    assert main(["doctor"]) == 0
    human = capsys.readouterr().out
    assert "Test chip" in human and "Test CPU" in human
