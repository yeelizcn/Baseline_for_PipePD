#!/usr/bin/env python3
"""Minimal OpenAI-compatible proxy for vLLM V0 Mooncake PD serving."""

from __future__ import annotations

import argparse
import logging
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse


LOG = logging.getLogger("mooncake-pd-proxy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prefill", default="http://127.0.0.1:8010")
    parser.add_argument("--decode", default="http://127.0.0.1:8020")
    return parser.parse_args()


ARGS = parse_args()


@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=32)
    app.state.prefill = httpx.AsyncClient(
        base_url=ARGS.prefill, timeout=None, limits=limits
    )
    app.state.decode = httpx.AsyncClient(
        base_url=ARGS.decode, timeout=None, limits=limits
    )
    yield
    await app.state.prefill.aclose()
    await app.state.decode.aclose()


app = FastAPI(lifespan=lifespan)


async def forward(request: Request, endpoint: str):
    body = await request.json()
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    headers = {"X-Request-Id": request_id}

    prefill_body = dict(body)
    prefill_body["max_tokens"] = 1
    prefill_body["stream"] = False
    prefill_body.pop("stream_options", None)

    prefill_response = await request.app.state.prefill.post(
        endpoint, json=prefill_body, headers=headers
    )
    if not prefill_response.is_success:
        raise HTTPException(
            status_code=prefill_response.status_code,
            detail=f"Prefill failed: {prefill_response.text[:2000]}",
        )

    LOG.info("prefill complete request_id=%s endpoint=%s", request_id, endpoint)
    decode_request = request.app.state.decode.build_request(
        "POST", endpoint, json=body, headers=headers
    )
    decode_response = await request.app.state.decode.send(
        decode_request, stream=bool(body.get("stream"))
    )
    if not decode_response.is_success:
        error_body = (await decode_response.aread()).decode(errors="replace")
        await decode_response.aclose()
        raise HTTPException(
            status_code=decode_response.status_code,
            detail=f"Decode failed: {error_body[:2000]}",
        )

    if body.get("stream"):
        async def chunks():
            try:
                async for chunk in decode_response.aiter_bytes():
                    yield chunk
            finally:
                await decode_response.aclose()

        return StreamingResponse(chunks(), media_type="text/event-stream")

    content = await decode_response.aread()
    content_type = decode_response.headers.get("content-type", "application/json")
    await decode_response.aclose()
    LOG.info("decode complete request_id=%s endpoint=%s", request_id, endpoint)
    return Response(content=content, media_type=content_type.split(";", 1)[0])


@app.post("/v1/completions")
async def completions(request: Request):
    return await forward(request, "/v1/completions")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await forward(request, "/v1/chat/completions")


@app.get("/health")
async def health():
    return {"status": "ok", "prefill": ARGS.prefill, "decode": ARGS.decode}


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=ARGS.host, port=ARGS.port)
