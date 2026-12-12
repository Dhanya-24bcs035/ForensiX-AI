import io
import os

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from mongomock_motor import AsyncMongoMockClient
from PIL import Image

from deep_learning.architectures.forensix_net import ForensiXNet


def png_bytes(size=96, seed=0):
    rng = np.random.default_rng(seed)
    arr = (rng.random((size, size, 3)) * 255).astype(np.uint8)
    b = io.BytesIO(); Image.fromarray(arr).save(b, "PNG"); return b.getvalue()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Isolated app. The checkpoint is a RANDOMLY INITIALISED tiny model used only to exercise the
    plumbing; the real app never ships or fabricates one."""
    ck_dir = tmp_path / "ck"; ck_dir.mkdir()
    m = ForensiXNet("rgb_noise_attn", pretrained=False)
    torch.save(dict(state_dict=m.state_dict(), mode="rgb_noise_attn", img_size=64, epoch=0,
                    class_names=["authentic", "splicing", "copy_move"]), ck_dir / "best.pt")
    monkeypatch.setenv("MODEL_CHECKPOINT", str(ck_dir / "best.pt"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("JWT_SECRET", "test-secret")
    from app.core.config import get_settings
    get_settings.cache_clear()
    from app.main import create_app
    app = create_app(db=AsyncMongoMockClient()["t"])
    with TestClient(app) as c:
        yield c, tmp_path
    get_settings.cache_clear()


def register(c, email="a@x.com", name="Ann"):
    r = c.post("/api/auth/register", json={"name": name, "email": email, "password": "password123"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def up(c, h, data=None, name="t.png", ctype="image/png"):
    return c.post("/api/analyze", headers=h, files={"file": (name, png_bytes() if data is None else data, ctype)})


def test_health_and_model_ready(env):
    c, _ = env
    j = c.get("/api/health").json()
    assert j["status"] == "ok" and j["model_ready"] is True


def test_auth_flow(env):
    c, _ = env
    register(c)
    assert c.post("/api/auth/register", json={"name": "A", "email": "a@x.com", "password": "password123"}).status_code == 409
    assert c.post("/api/auth/login", json={"email": "a@x.com", "password": "wrong-pass-1"}).status_code == 401
    ok = c.post("/api/auth/login", json={"email": "A@x.com", "password": "password123"})
    assert ok.status_code == 200 and ok.json()["user"]["email"] == "a@x.com"
    assert c.post("/api/auth/register", json={"name": "A", "email": "b@x.com", "password": "short"}).status_code == 422
    assert c.get("/api/history").status_code == 401


def test_analyze_and_history_roundtrip(env):
    c, tmp = env
    h = register(c)
    r = up(c, h)
    assert r.status_code == 201, r.text
    a = r.json()
    assert a["result"] in ("authentic", "forged") and 0 <= a["forged_probability"] <= 1
    assert abs(sum(a["category_probs"].values()) - 1) < 1e-4 and "Object removal" in a["category_note"]
    assert (tmp / "storage" / "analyses").exists()
    for k in ("upload", "mask", "overlay", "heatmap", "gradcam", "residual"):
        f = c.get(f"/api/history/{a['id']}/files/{k}", headers=h)
        assert f.status_code == 200 and f.headers["content-type"].startswith("image/")
    hist = c.get("/api/history", headers=h).json()
    assert hist["total"] == 1
    assert c.get("/api/history?q=zzz", headers=h).json()["total"] == 0
    st = c.get("/api/dashboard/stats", headers=h).json()
    assert st["total"] == 1 and st["authentic"] + st["forged"] == 1 and st["model"]["ready"]
    assert c.delete(f"/api/history/{a['id']}", headers=h).status_code == 204
    assert c.get(f"/api/history/{a['id']}", headers=h).status_code == 404
    assert not any((tmp / "storage" / "analyses").rglob("*.png"))


def test_users_cannot_see_each_others_data(env):
    c, _ = env
    h1, h2 = register(c, "a@x.com"), register(c, "b@x.com", "Bob")
    aid = up(c, h1).json()["id"]
    assert c.get(f"/api/history/{aid}", headers=h2).status_code == 404
    assert c.get(f"/api/history/{aid}/files/upload", headers=h2).status_code == 404
    assert c.delete(f"/api/history/{aid}", headers=h2).status_code == 404
    assert c.post("/api/reports", headers=h2, json={"analysis_id": aid}).status_code == 404
    assert c.get("/api/history", headers=h2).json()["total"] == 0


def test_upload_validation(env):
    c, _ = env
    h = register(c)
    assert up(c, h, b"hello", "x.txt", "text/plain").status_code == 415
    assert up(c, h, b"not really a png", "x.png").status_code == 415
    assert up(c, h, b"\x89PNG\r\n\x1a\n" + b"junk" * 20, "x.png").status_code == 400
    assert up(c, h, b"", "x.png").status_code == 400
    assert up(c, h, b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024), "big.png").status_code == 413
    assert up(c, h, png_bytes(), "../../evil.png").status_code == 201  # path stripped, never used on disk
    assert c.get("/api/history", headers=h).json()["items"][0]["filename"] == "evil.png"


def test_report_pdf(env):
    c, _ = env
    h = register(c)
    aid = up(c, h).json()["id"]
    r = c.post("/api/reports", headers=h, json={"analysis_id": aid})
    assert r.status_code == 201, r.text
    rid = r.json()["id"]
    pdf = c.get(f"/api/reports/{rid}", headers=h)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF") and len(pdf.content) > 3000
    assert len(c.get("/api/reports", headers=h).json()) == 1


def test_model_metrics_never_invented(env):
    c, _ = env
    h = register(c)
    j = c.get("/api/model/metrics", headers=h).json()
    assert j["available"] is False and j["metrics"] is None and j["ablation"] is None


def test_503_without_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CHECKPOINT", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "s")); monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "r"))
    from app.core.config import get_settings
    get_settings.cache_clear()
    from app.main import create_app
    with TestClient(create_app(db=AsyncMongoMockClient()["t2"])) as c:
        h = register(c)
        r = up(c, h)
        assert r.status_code == 503 and "checkpoint" in r.json()["detail"].lower()
        assert c.get("/api/health").json()["model_ready"] is False
    get_settings.cache_clear()
