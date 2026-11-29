import base64

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import FakeProvider
from app.main import create_app

KEY = {"X-Device-Key": "k1"}


def client(reply="I would like some water, please.", refuse=False, per_minute=60):
    fake = FakeProvider(reply, refuse)
    s = Settings(model="test-model", device_keys=frozenset({"k1"}), allow_no_auth=False,
                 rate_limit_per_minute=per_minute)
    return TestClient(create_app(s, fake)), fake


def test_health():
    c, _ = client()
    assert c.get("/health").json()["status"] == "ok"


def test_requires_device_key():
    c, _ = client()
    assert c.post("/v1/compose", json={"glosses": ["WATER"]}).status_code == 401
    assert c.post("/v1/compose", json={"glosses": ["WATER"]}, headers={"X-Device-Key": "bad"}).status_code == 401


def test_compose_builds_prompt_in_requested_language():
    c, fake = client()
    r = c.post("/v1/compose", headers=KEY, json={
        "glosses": ["I", "WANT", "WATER"], "language": "te",
        "recent": [{"speaker": "other", "text": "Can I help you?"}]})
    assert r.status_code == 200 and r.json()["text"].startswith("I would like")
    call = fake.calls[0]
    assert "Telugu" in call["system"]
    assert "I WANT WATER" in call["content"][0]["text"]
    assert "Other person: Can I help you?" in call["content"][0]["text"]
    assert call["effort"] == "low"


def test_validation_errors():
    c, _ = client()
    assert c.post("/v1/compose", headers=KEY, json={"glosses": []}).status_code == 422
    assert c.post("/v1/compose", headers=KEY, json={"glosses": ["A"], "language": "fr"}).status_code == 422


def test_describe_image_and_bad_base64():
    c, fake = client("A door is ahead, slightly to the right.")
    img = base64.b64encode(b"\xff\xd8\xff fake jpeg").decode()
    r = c.post("/v1/describe", headers=KEY, json={"image_base64": img, "mode": "read_text", "language": "hi"})
    assert r.status_code == 200
    assert fake.calls[0]["content"][0]["type"] == "image" and "Hindi" in fake.calls[0]["system"]
    assert c.post("/v1/describe", headers=KEY, json={"image_base64": "not base64!!"}).status_code == 400


def test_refusal_maps_to_422():
    c, _ = client(refuse=True)
    assert c.post("/v1/translate", headers=KEY, json={"text": "hello", "target": "hi"}).status_code == 422


def test_rate_limit():
    c, _ = client(per_minute=2)
    body = {"text": "hello", "target": "te"}
    assert [c.post("/v1/translate", headers=KEY, json=body).status_code for _ in range(3)] == [200, 200, 429]
