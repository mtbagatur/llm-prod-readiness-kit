"""A fault-injecting proxy in front of the model server, for outage drills.

    python scripts/flaky_proxy.py --upstream http://localhost:11434 --port 11435

Point CHAT_API_BASE at http://localhost:11435/v1, then switch faults at runtime:
    curl -X POST localhost:11435/_chaos -d '{"mode": "flaky", "rate": 0.3}'
Modes: ok, error (HTTP 503), ratelimit (HTTP 429), slow (delay_s, then forward),
flaky (`rate` share of requests get a 503). For "provider unreachable", stop the proxy.
"""
import argparse
import asyncio
import random

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

app = FastAPI()
chaos = {"mode": "ok", "rate": 1.0, "delay_s": 30.0}
stats = {"requests": 0, "injected": 0}
upstream: httpx.AsyncClient


@app.post("/_chaos")
async def set_chaos(request: Request):
    chaos.update(await request.json())
    stats.update(requests=0, injected=0)
    return chaos


@app.get("/_chaos")
async def get_chaos():
    return chaos | stats


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def forward(path: str, request: Request):
    stats["requests"] += 1
    mode = chaos["mode"]
    hit = mode != "flaky" or random.random() < chaos["rate"]
    if mode != "ok" and hit:
        stats["injected"] += 1
        if mode in ("error", "flaky"):
            return Response('{"error": "injected outage"}', status_code=503, media_type="application/json")
        if mode == "ratelimit":
            return Response('{"error": "injected rate limit"}', status_code=429, media_type="application/json")
        if mode == "slow":
            await asyncio.sleep(chaos["delay_s"])
    resp = await upstream.request(request.method, f"/{path}", content=await request.body(),
                                  headers={"content-type": request.headers.get("content-type", "application/json")})
    return Response(resp.content, status_code=resp.status_code, media_type=resp.headers.get("content-type"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", default="http://localhost:11434")
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()
    upstream = httpx.AsyncClient(base_url=args.upstream, timeout=120)
    uvicorn.run(app, port=args.port, log_level="warning")
