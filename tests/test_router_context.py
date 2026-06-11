import asyncio
import json

import httpx

from core.router import Router
from core.state import Message


def run(coro):
    return asyncio.run(coro)


def test_router_uses_openai_compatible_endpoint():
    run(_test_router_uses_openai_compatible_endpoint())


async def _test_router_uses_openai_compatible_endpoint():
    requests = []

    async def handler(request):
        requests.append(request)
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "gpt-oss-20b-local"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"targets":["gpt-oss"],"reason":"tool task","confidence":0.9}'
                        }
                    }
                ]
            },
        )

    router = Router(
        agent_names=["qwen", "gemma", "gpt-oss"],
        agent_descriptions={"gpt-oss": "tool-capable local worker"},
        primary_base_url="http://router.test",
        primary_model="gpt-oss-20b-local",
        primary_api_type="openai",
    )
    await router._http_client.aclose()
    router._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://router.test",
    )

    targets = await router.route(Message(sender="user", recipients=[], content="請檢查專案檔案"))

    assert targets == ["gpt-oss"]
    assert len(requests) == 1
    await router.close()


def test_router_context_allows_follow_up_without_agent_name():
    run(_test_router_context_allows_follow_up_without_agent_name())


async def _test_router_context_allows_follow_up_without_agent_name():
    captured_user_prompt = {}

    async def handler(request):
        payload = json.loads(request.content)
        captured_user_prompt["text"] = payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"targets":["gpt-oss"],"reason":"follow-up asks same tool-capable agent","confidence":0.82}'
                        }
                    }
                ]
            },
        )

    router = Router(
        agent_names=["qwen", "gemma", "gpt-oss"],
        agent_descriptions={
            "qwen": "low-cost summarizer",
            "gemma": "long-context reader",
            "gpt-oss": "tool-capable local worker",
        },
        primary_base_url="http://router.test",
        primary_model="gpt-oss-20b-local",
        primary_api_type="openai",
    )
    await router._http_client.aclose()
    router._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    context = [
        Message(sender="user", recipients=["gpt-oss"], content="請檢查目前專案根目錄有哪些檔案。"),
        Message(sender="gpt-oss", recipients=["user"], content="main.py 是主要入口。"),
    ]
    targets = await router.route(
        Message(sender="user", recipients=[], content="那 README 也一起看一下是否完整。"),
        context_messages=context,
    )

    assert targets == ["gpt-oss"]
    prompt = captured_user_prompt["text"]
    assert "Recent conversation context" in prompt
    assert "gpt-oss" in prompt
    assert "README" in prompt
    await router.close()
