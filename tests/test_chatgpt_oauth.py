from __future__ import annotations

import asyncio
import json
import os
import stat

import httpx

from skydive_agent.config import LLMConfig
from skydive_agent.llm import client as client_module
from skydive_agent.llm.chatgpt_oauth import ChatGPTOAuthStore
from skydive_agent.llm.client import UnifiedDualModeLLM


class _TokenStore:
    def access_token(self) -> str:
        return "test-oauth-token"


def test_oauth_store_status_is_safe_and_token_file_is_private(tmp_path):
    path = tmp_path / "chatgpt-oauth.json"
    store = ChatGPTOAuthStore(path)
    assert store.status()["connected"] is False

    store._write({"access_token": "redacted-test", "refresh_token": "refresh", "expires_at": 9_999_999_999})
    assert store.status()["connected"] is True
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    store.clear()
    assert not path.exists()


def test_responses_payload_keeps_system_instructions_and_screenshots():
    llm = UnifiedDualModeLLM(
        LLMConfig(dialect="chatgpt_oauth", base_url="https://api.openai.com/v1", model="gpt-5.2-codex")
    )
    instructions, items = llm._responses_messages(
        [
            {"role": "system", "content": "Use concise actions."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Click the blue button."},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}},
                ],
            },
        ]
    )
    assert instructions == "Use concise actions."
    assert items == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Click the blue button."},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,abc"},
            ],
        }
    ]
    payload = llm.build_fast_action_payload([{"role": "user", "content": "hello"}])
    assert payload["model"] == "gpt-5.2-codex"
    assert payload["stream"] is True
    assert payload["store"] is False
    assert payload["input"][0]["content"][0]["type"] == "input_text"


def test_oauth_responses_stream_and_reflection_use_native_sse(monkeypatch):
    monkeypatch.setattr(client_module, "get_chatgpt_oauth_store", lambda: _TokenStore())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.openai.com/v1/responses")
        assert request.headers["authorization"] == "Bearer test-oauth-token"
        body = json.loads(request.content.decode())
        assert body["store"] is False
        assert body["stream"] is True
        assert "max_output_tokens" not in body
        text = "click 10 20\n" if body["input"][0]["content"][0]["text"] == "click" else '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
        usage = 3 if text.startswith("click") else 4
        events = [
            {"type": "response.output_text.delta", "delta": text},
            {"type": "response.completed", "response": {"usage": {"input_tokens": usage}}},
        ]
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = UnifiedDualModeLLM(
                LLMConfig(dialect="chatgpt_oauth", base_url="https://api.openai.com/v1", model="gpt-5.2-codex"),
                http_client=http,
            )
            chunks = [chunk async for chunk in llm.stream_fast_action([{"role": "user", "content": "click"}])]
            reflected = await llm.reflect_low_thinking([{"role": "user", "content": "verify"}])
            return chunks, reflected, dict(llm.last_usage)

    chunks, reflected, usage = asyncio.run(run())
    assert chunks == ["click 10 20\n"]
    assert reflected.content.startswith("{\"task_completed\": true")
    assert usage == {"input_tokens": 4}
