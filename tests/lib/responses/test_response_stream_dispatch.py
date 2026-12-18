from __future__ import annotations

import json

import httpx2
import pytest

from openai import OpenAI, AsyncOpenAI, _base_client
from openai._compat import PYDANTIC_V1
from openai.types.responses import ResponseStreamEvent, ResponseTextDeltaEvent


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
async def test_raw_responses_stream_dispatch_and_lenient_fallback(sync: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    text = {
        "type": "response.output_text.delta",
        "delta": "hello",
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "logprobs": [{"token": "hello", "logprob": -1}],
        "sequence_number": 1,
    }
    partial = {k: v for k, v in {**text, "sequence_number": 2}.items() if k != "logprobs"}
    unknown = {"type": "response.future_event", "sequence_number": 3}
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in (text, partial, unknown)).encode()
    transport = httpx2.MockTransport(
        lambda _request: httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )

    fallback = _base_client.construct_type
    calls: list[object] = []

    def capture_fallback(*, type_: object, value: object) -> object:
        if type_ is ResponseStreamEvent:
            calls.append(value)
        return fallback(type_=type_, value=value)

    monkeypatch.setattr(_base_client, "construct_type", capture_fallback)
    if sync:
        with OpenAI(api_key="test", http_client=httpx2.Client(transport=transport)) as client:
            with client.responses.create(model="test", input="test", stream=True) as stream:
                events = list(stream)
    else:
        async with AsyncOpenAI(api_key="test", http_client=httpx2.AsyncClient(transport=transport)) as client:
            async with await client.responses.create(model="test", input="test", stream=True) as stream:
                events = [event async for event in stream]

    first, second, third = events
    assert isinstance(first, ResponseTextDeltaEvent)
    assert first.delta == "hello"
    assert first.logprobs[0].logprob == -1.0
    assert isinstance(second, ResponseTextDeltaEvent)
    assert getattr(second, "logprobs", None) is None
    assert third.type == "response.future_event"
    assert calls == ([text, partial, unknown] if PYDANTIC_V1 else [partial, unknown])
