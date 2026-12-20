import json

import httpx
import pytest
from fastapi.testclient import TestClient

from support.api import create_app
from support.llm import Chat


@pytest.mark.parametrize("mode", ["approved", "unverified", "timeout"])
def test_provider_integration(tmp_path, mode):
    def respond(req):
        ctx = json.loads(json.loads(req.content)["messages"][1]["content"])
        assert ctx["question"] == "How do I reset my password?"
        if mode == "timeout":
            raise httpx.ReadTimeout("provider unavailable")
        text = (
            ctx["openings"][0] + " " + ctx["next_steps"][1]
            if mode == "approved"
            else "Your account has already been unlocked."
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"text": text})}}]}
        )

    chat = Chat("https://provider.invalid/chat", "", "example", httpx.MockTransport(respond))
    with TestClient(create_app("sqlite:///" + str(tmp_path / "db"), chat)) as api:
        item = api.post("/tickets", json={"message": "How do I reset my password?"}).json()
        assert item["engine"] == "llm"
        assert (item["status"] == "auto_resolved") == (mode == "approved")
        assert bool(item["reply"]) == (mode == "approved")
        assert "already been unlocked" not in api.get("/tickets").text
