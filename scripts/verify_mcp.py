"""Exercise a Twiggy deployment using fresh synthetic profiles and no model calls."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from time import monotonic
from urllib.parse import urlsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}


def require(condition, label):
    if not condition:
        raise RuntimeError(f"Failed check: {label}")


@asynccontextmanager
async def session(url, token):
    async with (
        httpx.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}, timeout=45
        ) as http,
        streamable_http_client(url + "/mcp", http_client=http) as (read, write, _),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        yield client


async def call(client, tool, *, error=None, **args):
    response = await client.call_tool(tool, args)
    data = response.structuredContent
    require(not response.isError and isinstance(data, dict), f"{tool} response schema")
    require(data.get("ok") is (error is None), f"{tool} result")
    if error:
        require(data.get("code") == error, f"{tool} must reject with {error}")
    return data


async def verify(url):
    parts = urlsplit(url)
    require(
        parts.hostname
        and not (
            parts.username
            or parts.password
            or parts.query
            or parts.fragment
            or parts.path
        )
        and (
            parts.scheme == "https"
            or (parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"})
        ),
        "pass the HTTPS origin without a path, credentials or query (HTTP allowed on loopback)",
    )
    profile = {
        "city": "Bengaluru",
        "diet": "veg",
        "allergens": ["peanut"],
        "budget": 500,
    }
    start = monotonic()
    async with httpx.AsyncClient(
        base_url=url, timeout=120, follow_redirects=False
    ) as http:
        health = (await http.get("/api/health")).raise_for_status().json()
        require(health["ready"] and health["restaurants"] == 120, "seed and database")
        print(f"PASS readiness in {monotonic() - start:.2f}s", flush=True)
        home = (await http.get("/")).raise_for_status()
        require(
            "/assets/" in home.text and "text/html" in home.headers["content-type"],
            "React bundle",
        )
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            response = await http.post("/mcp", headers=headers, json={})
            require(response.status_code == 401, "direct /mcp auth without redirects")
        tokens = []
        for _ in range(2):
            response = await http.post("/api/eval/token", json=profile)
            tokens.append(response.raise_for_status().json()["token"])
        require(
            all(tokens) and tokens[0] != tokens[1], "distinct evaluation identities"
        )
    print("PASS web UI, bearer enforcement and token issuance", flush=True)

    async with session(url, tokens[0]) as buyer, session(url, tokens[1]) as other:
        tools = (await buyer.list_tools()).tools
        require(
            {t.name for t in tools} == TOOLS
            and all(t.inputSchema and t.outputSchema for t in tools),
            "eight typed tools",
        )
        found = await call(buyer, "search_restaurants", query="Chaat Hub 1")
        require(
            any(r["restaurant_id"] == "R001" for r in found["restaurants"]), "search"
        )
        menu = await call(buyer, "get_menu", restaurant_id="R001")
        ids = {item["dish_id"] for item in menu["dishes"]}
        require(
            "D0001" in ids and not ids.intersection({"D0002", "D0010"}), "filtered menu"
        )
        await call(buyer, "add_to_cart", dish_id="D0002", error="DIET")
        await call(buyer, "add_to_cart", dish_id="D0010", error="ALLERGEN")
        await call(
            buyer,
            "add_to_cart",
            dish_id="D0001",
            quantity=2,
            error="BUDGET_APPROVAL_REQUIRED",
        )
        require(
            not (await call(buyer, "view_cart"))["items"],
            "rejected edits preserved cart",
        )
        await call(buyer, "add_to_cart", dish_id="D0001")
        require(not (await call(other, "view_cart"))["items"], "cart isolation")
        quote = await call(buyer, "preview_order")
        require(
            quote["total"] == 343
            and len(quote["items"]) == 1
            and quote["items"][0]["dish_id"] == "D0001",
            "exact simulated purchase",
        )
        key = quote["confirmation_id"]
        await call(other, "place_order", confirmation_id=key, error="INVALID_PREVIEW")
        print(
            "PASS eight schemas, search, menu, dietary limits, budget and checkout isolation",
            flush=True,
        )
        # Scripted affirmative reply to this exact simulated preview only.
        receipt = await call(buyer, "place_order", confirmation_id=key)
        order = receipt["order_id"]
        await call(buyer, "place_order", confirmation_id=key, error="STALE")
        await call(other, "track_order", order_id=order, error="NOT_FOUND")
        tracked = await call(buyer, "track_order", order_id=order)
        require(tracked["total"] == 343 and tracked["can_cancel"], "track fresh order")
        cancelled = await call(buyer, "cancel_order", order_id=order)
        require(cancelled["status"] == "CANCELLED", "cancellation")
    print("PASS confirmed simulated order, replay rejection, tracking and cancellation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "origin", help="Twiggy service origin. Creates and cancels one simulated order."
    )
    asyncio.run(verify(parser.parse_args().origin.rstrip("/")))
