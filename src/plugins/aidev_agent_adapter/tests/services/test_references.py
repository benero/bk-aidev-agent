import asyncio
import json
import re
import time

import httpx
import pytest
from ag_ui.core import CustomEvent
from aidev_agent_adapter.exceptions import PlatformError
from aidev_agent_adapter.services.builtin_mcp import BUILTIN_NAME, knowledge_prompt
from aidev_agent_adapter.services.config_sync import ConfigSynchronizer
from aidev_agent_adapter.services.journal import Journal
from aidev_agent_adapter.services.proxies.mcp_proxy import runtime_mcp_config
from aidev_agent_adapter.services.references import References, ReferenceTurns
from aidev_agent_adapter.services.tool_runtime import ToolRuntime

PREVIEW = "https://portal/agent-develop/knowledgebase?doc=1"


def results(source):
    return {
        "matched": True,
        "passages": [f"文档标题：Guide\n来源链接：{source}\n\ntext"],
        "sources": [{"display_name": "Guide", "path": source, "preview_path": PREVIEW, "other": "private"}],
    }


def test_reference_contract():
    refs = References()
    result = results("https://example.com/source")
    result["sources"] *= 2
    result["passages"].extend(["来源链接：https://example.com/source\nsecond", "来源链接：https://other/no"])
    answer = refs.result(result, time.monotonic())
    assert len(answer["reference_documents"]) == 1
    doc = answer["reference_documents"][0]
    assert doc == {
        "citation_index": 1,
        "name": "[1] Guide",
        "url": PREVIEW,
        "originFile": "https://example.com/source",
        "metadata": {"display_name": "Guide", "path": "https://example.com/source", "preview_path": PREVIEW},
    }
    assert all(p.startswith("引用编号：[1]") for p in answer["passages"][:2])
    assert answer["passages"][2] == result["passages"][2]
    assert answer["sources"] == result["sources"]
    assert refs.result(results("https://different"), time.monotonic())["reference_documents"][0]["citation_index"] == 2
    assert refs.result(result, time.monotonic())["reference_documents"] == [doc]


def test_uploaded_file_uses_preview_and_invalid_links_are_not_clickable():
    item = results(PREVIEW)
    item["sources"] = [
        {"file_name": "File", "preview_path": PREVIEW.replace("/agent", "//agent")},
        {"path": "javascript:bad"},
        None,
    ]
    (doc,) = References().result(item, time.monotonic())["reference_documents"]
    assert doc["name"] == "[1] File" and doc["url"] == PREVIEW and doc["originFile"] == ""
    assert (
        References().result({"passages": [], "sources": item["sources"]}, time.monotonic())["reference_documents"] == []
    )


def test_cancelled_scope_never_emits_to_next_prompt():
    turns = ReferenceTurns()
    events = []
    with turns.bind(events.append) as key:
        old = turns.resolve(key)
    with turns.bind(events.append) as current:
        assert current != key
        with pytest.raises(PlatformError):
            turns.resolve(key)
        old.result(results("https://old"), time.monotonic())
        assert not events


async def test_concurrent_mcp_reference_events_and_replay(settings, platform, api_data, monkeypatch):
    api_data["agent"].update(runtime_mcp=True, config_generation=17, knowledgebases={"items": [{"code": "demo"}]})
    snapshot = await ConfigSynchronizer(settings, platform).sync()
    journal = Journal(settings.journal_path, settings.identity)

    async def request(self, token, action, **params):
        if action == "list":
            return {"tools": [], "knowledge": True}
        assert set(params["arguments"]) == {"query"}
        query = params["arguments"]["query"]
        if query == "error":
            raise PlatformError("failed")
        await asyncio.sleep(0)
        return {"result": results("https://example.com/" + query) if query else {}}

    monkeypatch.setattr(ToolRuntime, "_request", request)
    try:
        async with (
            runtime_mcp_config(snapshot.mcp_routes, "test") as urls,
            httpx.AsyncClient(trust_env=False) as client,
        ):

            async def rpc(method, **params):
                res = await client.post(
                    urls[BUILTIN_NAME], json={"id": 1, "jsonrpc": "2.0", "method": method, "params": params}
                )
                return res.json()["result"]

            schema = (await rpc("tools/list"))["tools"][0]["inputSchema"]
            assert set(schema["required"]) == {"query", "reference_key"}

            async def call(key, query):
                return await rpc(
                    "tools/call", name="knowledge_retrieval", arguments={"query": query, "reference_key": key}
                )

            async def turn(run):
                journal.claim(run, "thread-" + run, {})
                with knowledge_prompt(snapshot, journal, run, "question") as prompt:
                    key = re.search(r'reference_key="([a-f0-9]+)"', prompt)[1]
                    assert not (await call(key, run))["isError"]
                    assert (await call(key, "error"))["isError"]
                assert (await call(key, run))["isError"]
                events = [CustomEvent.model_validate(v["event"]) for v in journal.replay(run, 1)]
                assert [v.name for v in events] == [
                    "knowledge_rag_start",
                    "knowledge_rag_result",
                    "knowledge_rag_end",
                    "knowledge_rag_start",
                    "knowledge_rag_end",
                ]
                result = events[1]
                assert result.value[0]["originFile"] == "https://example.com/" + run
                data = result.raw_event["data"]
                assert data["data"] == [
                    {"name": "Guide", "citation_index": 1, "originFile": PREVIEW, "url": "https://example.com/" + run}
                ]
                assert data["message_id"] and data["duration"] >= 0
                assert key not in json.dumps(journal.replay(run))

            await asyncio.gather(turn("first"), turn("second"))
    finally:
        journal.close()


async def test_tool_only_keeps_prompt(settings, platform, api_data):
    api_data["agent"].update(runtime_mcp=True, config_generation=20, knowledgebases={"items": []})
    snapshot = await ConfigSynchronizer(settings, platform).sync()
    with knowledge_prompt(snapshot, None, "id", "prompt") as text:
        assert text == "prompt"
