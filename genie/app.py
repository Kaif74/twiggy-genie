"""ASGI entry point and HTTP adapters."""

import asyncio
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import urlsplit

from argon2.exceptions import VerifyMismatchError
from fastapi import FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import chat_replay as replay
from . import commerce as co
from . import db as d
from .catalog import Diet, DishType, Profile, Restrictions, Strict, catalogue
from .history_epoch import public_preferences, with_memory_epoch
from .tools import bearer, execute, hosts, mcp, transport


@asynccontextmanager
async def lifespan(app):
    d.seed()
    manager = mcp.session_manager
    try:
        async with manager.run():
            yield
    finally:
        # The SDK manager is single-use; allow tests and in-process restarts
        # to enter the application lifespan again after a clean shutdown.
        manager._has_started = False


app = FastAPI(
    title="Twiggy Genie",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=[h.split(":")[0] for h in hosts] + ["[::1]"]
)
rates = defaultdict(deque)


def throttle(key, count):
    t = time.monotonic()
    q = rates[key]
    while q and t - q[0] > 60:
        q.popleft()
    if len(q) >= count:
        raise d.Problem("RATE_LIMIT", "Please try again in a minute.", 429)
    q.append(t)
    if len(rates) > 10000:
        for k in list(rates):
            if not rates[k] or rates[k][-1] < t - 60:
                del rates[k]


def rejected(e):
    return JSONResponse(
        e.body,
        status_code=e.status,
        headers={"WWW-Authenticate": "Bearer"} if e.status == 401 else {},
    )


@app.exception_handler(d.Problem)
async def handle(req, e):
    return rejected(e)


@app.exception_handler(RequestValidationError)
async def invalid(req, e):
    return JSONResponse(
        {
            "ok": False,
            "code": "INVALID",
            "message": "Check "
            + ", ".join(str(x["loc"][-1]) for x in e.errors())
            + ".",
        },
        422,
    )


def token(req):
    auth = req.headers.get("authorization", "")
    return (
        auth[7:]
        if auth.lower().startswith("bearer ")
        else req.cookies.get("twiggy", "")
    )


def person(req, web=True):
    with d.transaction(False) as db:
        return d.identify(db, token(req), web)


@app.middleware("http")
async def security(req, call_next):
    path = req.url.path
    origin = req.headers.get("origin")
    if (
        req.method not in ("GET", "HEAD", "OPTIONS")
        and origin
        and urlsplit(origin).netloc != req.headers.get("host")
        and not req.headers.get("authorization")
    ):
        return JSONResponse({"message": "Check origin."}, 403)
    ctx = None
    lease_ctx = None
    try:
        if path in ("/api/auth/login", "/api/auth/signup", "/api/eval/token"):
            throttle(
                (req.client.host if req.client else "local", path),
                240 if path.endswith("token") else 25,
            )
        # Browser tabs share cookies, but each rendered document belongs to one
        # account. Reject a stale document before any route reads or writes state
        # for the replacement account. This is an identity consistency check,
        # never an alternate authentication mechanism.
        expected_user = req.headers.get("x-twiggy-user")
        if path.startswith("/api/") and expected_user is not None:
            actor = await asyncio.to_thread(person, req)
            if actor.id != expected_user:
                raise d.Problem(
                    "ACCOUNT_CHANGED", "Your account changed. Refresh this page."
                )
        if (
            path == "/api/me"
            and req.method == "PATCH"
            and not req.headers.get("authorization")
            and (req.headers.get("sec-fetch-mode") or req.headers.get("sec-fetch-site"))
            and expected_user is None
        ):
            # A pre-update browser bundle cannot identify its rendered account.
            # Fail closed rather than saving stale fields; programmatic REST
            # clients without Fetch Metadata retain their existing contract.
            raise d.Problem("ACCOUNT_CHANGED", "Refresh this page before saving.")
        if path.rstrip("/") == "/mcp":
            if not req.headers.get("authorization", "").lower().startswith("bearer "):
                raise d.Problem("UNAUTHORIZED", "Bearer token required.", 401)
            person(req, False)
            ctx = bearer.set(token(req))
            lease_ctx = replay.lease_header.set(req.headers.get(replay.HEADER, ""))
        resp = await call_next(req)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["X-Frame-Options"] = "DENY"
        if path.startswith(("/api", "/mcp")):
            resp.headers["Cache-Control"] = "no-store"
        return resp
    except d.Problem as e:
        return rejected(e)
    finally:
        if ctx is not None:
            bearer.reset(ctx)
        if lease_ctx is not None:
            replay.lease_header.reset(lease_ctx)


@app.get("/api/health")
def health():
    with d.transaction(False) as db:
        db.execute(select(1))
    return {"ready": len(d.DISH) == 3000, "restaurants": len(d.REST)}


@app.post("/api/eval/token")
def evaluate(body: Profile):
    with d.transaction() as db:
        _, raw = d.make_user(db, body.model_dump())
        return {"token": raw}


class Login(Strict):
    email: str = Field(
        min_length=3, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    )
    password: str = Field(min_length=8, max_length=128)


class Signup(Login):
    name: str = Field(min_length=1, max_length=50)
    profile: Profile


def public(u):
    return {
        "id": u.id,
        "name": u.name,
        "profile": u.profile,
        "preferences": public_preferences(u.preferences),
        "demo": u.kind == "demo",
    }


def session(resp, req, raw):
    resp.set_cookie(
        "twiggy",
        raw,
        httponly=True,
        secure=req.url.scheme == "https" or os.getenv("SECURE_COOKIE") == "1",
        samesite="lax",
        max_age=604800,
        path="/",
    )


@app.post("/api/auth/signup")
def signup(body: Signup, req: Request, response: Response):
    try:
        with d.transaction() as db:
            u, raw = d.make_user(
                db,
                body.profile.model_dump(),
                "user",
                body.name,
                body.email.lower(),
                body.password,
            )
    except IntegrityError:
        raise d.Problem("UNAVAILABLE", "Unable to register with this email.")
    session(response, req, raw)
    return public(u)


@app.post("/api/auth/demo")
def guest(req: Request, response: Response):
    throttle(("demo", req.client.host), 60)
    with d.transaction() as db:
        u, raw = d.make_user(
            db, Profile(diet="veg", allergens=["peanut"]).model_dump(), "demo", "Guest"
        )
    session(response, req, raw)
    return public(u)


@app.post("/api/auth/login")
def login(body: Login, req: Request, response: Response):
    with d.transaction() as db:
        u = db.scalar(select(d.User).where(d.User.email == body.email.lower()))
        try:
            valid = u and d.hasher.verify(u.password, body.password)
        except VerifyMismatchError:
            valid = False
        if not valid:
            raise d.Problem("CREDENTIALS", "Check your email and password.", 401)
        session(response, req, d.issue(db, u))
        return public(u)


@app.post("/api/auth/logout")
def logout(req: Request, response: Response, as_guest: bool = False):
    if as_guest:
        throttle(("demo", req.client.host), 60)
    with d.transaction() as db:
        rec = db.get(d.Token, d.digest(token(req)))
        if rec:
            db.delete(rec)
        if as_guest:
            # The browser always opens a guest workspace after logout. Create it
            # atomically with logout, so other tabs can reload the same cookie
            # rather than race to create separate guests.
            _, raw = d.make_user(
                db,
                Profile(diet="veg", allergens=["peanut"]).model_dump(),
                "demo",
                "Guest",
            )
    if as_guest:
        session(response, req, raw)
    else:
        response.delete_cookie("twiggy")
    return {"ok": True}


@app.get("/api/me")
def me(req: Request):
    return {**public(person(req)), "cities": list(d.CENTRES)}


class Preferences(Strict):
    enabled: bool = True
    spice: Literal["mild", "spicy", "any"] = "any"
    cuisine: str = Field("", max_length=60)


class Account(Strict):
    profile: Profile | None = None
    preferences: Preferences | None = None
    name: str | None = Field(None, min_length=1, max_length=50)


@app.patch("/api/me")
def update(body: Account, req: Request):
    with d.transaction() as db:
        actor = d.identify(db, token(req), True)
        # Match commerce and fenced chat writes: cart locks before user
        # locks, deterministic order for multi-cart profile invalidation.
        carts = []
        if body.profile:
            carts = list(db.scalars(
                select(d.Cart).where(
                    (d.Cart.owner == actor.id)
                    | d.Cart.id.in_(select(d.Member.cart).where(d.Member.user == actor.id))
                ).order_by(d.Cart.id).with_for_update()
            ))
        u = db.scalar(
            select(d.User)
            .where(d.User.id == actor.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if body.name:
            u.name = body.name
        if body.profile:
            u.profile = body.profile.model_dump()
            u.version += 1
            for c in carts:
                c.extra = None
                co.invalidate(db, c)
        if body.preferences:
            u.preferences = with_memory_epoch(u.preferences, body.preferences.model_dump())
        return public(u)


@app.get("/api/restaurants")
def search(
    req: Request,
    query: str = "",
    cuisine: str | None = None,
    city: str | None = None,
    diet: Diet | None = None,
    dish_type: DishType | None = None,
    allergens: Annotated[list[str] | None, Query()] = None,
    max_price: Annotated[int | None, Query(ge=0)] = None,
    min_price: Annotated[int | None, Query(ge=0)] = None,
    min_dish_rating: Annotated[float | None, Query(ge=0, le=5)] = None,
    max_eta: Annotated[int | None, Query(ge=0)] = None,
    min_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    max_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    min_rating: float | None = None,
    veg_only: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    cart_id: str | None = None,
    expected_revision: Annotated[int | None, Query(ge=0)] = None,
    quantity: Annotated[int, Query(ge=1, le=100)] = 1,
    shared: bool = False,
):
    args = locals().copy()
    args.pop("req")
    return execute(token(req), catalogue, args)


@app.get("/api/restaurants/{restaurant_id}/menu")
def menu(
    req: Request,
    restaurant_id: str,
    query: str = "",
    diet: Diet | None = None,
    dish_type: DishType | None = None,
    allergens: Annotated[list[str] | None, Query()] = None,
    max_price: Annotated[int | None, Query(ge=0)] = None,
    min_price: Annotated[int | None, Query(ge=0)] = None,
    min_dish_rating: Annotated[float | None, Query(ge=0, le=5)] = None,
    max_eta: Annotated[int | None, Query(ge=0)] = None,
    min_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    max_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    veg_only: bool = False,
    cart_id: str | None = None,
    expected_revision: Annotated[int | None, Query(ge=0)] = None,
    quantity: Annotated[int, Query(ge=1, le=100)] = 1,
    shared: bool = False,
):
    args = locals().copy()
    args.pop("req")
    return execute(token(req), catalogue, args)


@app.get("/api/cart")
def view(req: Request, cart_id: str | None = None):
    return execute(token(req), co.cart, {"cart_id": cart_id})


class Edit(Strict):
    dish_id: str | None = None
    quantity: int = Field(1, ge=1, le=100, strict=True)
    operation: Literal["add", "set", "swap", "remove", "limit", "restrict"] = "add"
    line_id: str | None = None
    cart_id: str | None = None
    shared: bool = False
    expected_revision: int | None = None
    constraints: Restrictions | None = None
    new_limit: int | None = Field(None, ge=0, le=1000000)
    budget_approval: str | None = None


@app.post("/api/cart/items")
def edit(req: Request, body: Edit):
    return execute(token(req), co.change, body.model_dump(exclude_none=True))


@app.patch("/api/cart/items/{line_id}")
def amend(req: Request, line_id: str, body: Edit):
    return execute(
        token(req),
        co.change,
        {
            **body.model_dump(exclude_none=True),
            "line_id": line_id,
            "operation": "swap" if body.dish_id else "set",
        },
    )


@app.delete("/api/cart/items/{line_id}")
def remove(req: Request, line_id: str, cart_id: str | None = None):
    return execute(
        token(req),
        co.change,
        {"line_id": line_id, "operation": "remove", "cart_id": cart_id},
    )


class Target(Strict):
    cart_id: str | None = None


class Confirm(Strict):
    confirmation_id: str
    second_confirmation_id: str | None = None
    request_id: str | None = None


@app.post("/api/orders/preview")
def quote(req: Request, body: Target | None = None):
    return execute(token(req), co.preview, (body or Target()).model_dump())


@app.post("/api/orders")
def checkout(req: Request, body: Confirm):
    return execute(token(req), co.place, body.model_dump())


@app.get("/api/orders")
def history(req: Request):
    with d.transaction(False) as db:
        actor = d.identify(db, token(req))
        return [
            co.status(x)
            for x in db.scalars(
                select(d.Order)
                .where(d.Order.owner == actor.id)
                .order_by(d.Order.created.desc())
                .limit(30)
            )
        ]


@app.get("/api/orders/{order_id}")
def track(req: Request, order_id: str):
    return execute(token(req), co.track, {"order_id": order_id})


@app.post("/api/orders/{order_id}/cancel")
def cancel(req: Request, order_id: str):
    return execute(token(req), co.track, {"order_id": order_id, "cancel": True})


@app.post("/api/groups")
def group(req: Request, body: Target | None = None):
    body = body or Target()
    with d.transaction() as db:
        u = d.identify(db, token(req), True)
        c = (
            co.locked(db, u, body.cart_id, True)
            if body.cart_id
            else d.Cart(owner=u.id, group=True)
        )
        if not c.group or c.closed:
            raise d.Problem("CLOSED", "Group unavailable.")
        code = d.uid()
        c.invite = d.digest(code)
        c.expiry = d.now() + 3600
        db.add(c)
        db.flush()
        return {"cart_id": c.id, "invite": code}


class Join(Strict):
    invite: str


@app.post("/api/groups/join")
def join(req: Request, body: Join):
    with d.transaction() as db:
        u = d.identify(db, token(req), True)
        c = db.scalar(
            select(d.Cart)
            .where(d.Cart.invite == d.digest(body.invite))
            .with_for_update()
        )
        if not c or c.closed or c.expiry < d.now():
            raise d.Problem("INVITE", "Invite expired or no longer active.", 404)
        if u.id != c.owner and not db.get(d.Member, (c.id, u.id)):
            db.add(d.Member(cart=c.id, user=u.id))
            co.invalidate(db, c)
        return {"cart_id": c.id}


@app.get("/api/groups")
def groups(req: Request):
    u = person(req)
    with d.transaction(False) as db:
        return [
            {"cart_id": c.id, "host": db.get(d.User, c.owner).name}
            for c in db.scalars(
                select(d.Cart).where(
                    d.Cart.group.is_(True),
                    d.Cart.closed.is_(False),
                    (d.Cart.owner == u.id)
                    | d.Cart.id.in_(select(d.Member.cart).where(d.Member.user == u.id)),
                )
            )
        ]


@app.get("/api/events")
async def events(req: Request, cart_id: str | None = None, order_id: str | None = None):
    raw = token(req)
    person(req)

    async def changes():
        previous = None
        for i in range(300):
            if await req.is_disconnected():
                return
            try:
                data = await asyncio.to_thread(
                    execute,
                    raw,
                    co.track if order_id else co.cart,
                    {"order_id": order_id} if order_id else {"cart_id": cart_id},
                    True,
                )
            except d.Problem:
                return
            if data != previous:
                yield f"data: {json.dumps(data)}\n\n"
                previous = data
            elif i % 10 == 0:
                yield ": alive\n\n"
            if data.get("status") in ("CANCELLED", "DELIVERED") or data.get("closed"):
                return
            await asyncio.sleep(1.5)

    return StreamingResponse(
        changes(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
    )


class ChatTarget(Target):
    # Client-generated opaque per-mounted-view identifier; not authentication.
    view_id: str | None = Field(None, min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")


class Selection(Strict):
    dish_id: str = Field(pattern=r"^D[0-9]{4}$")
    result_set_id: str | None = Field(None, min_length=16, max_length=100)
    shared: bool = False


class Message(ChatTarget):
    text: str = Field(min_length=1, max_length=800)
    request_id: str = Field(min_length=8, max_length=100)
    selection: Selection | None = None


def require_visible_browser_scope(req, body):
    # Older cached browser bundles predate view IDs. They must refresh rather
    # than silently use the legacy single conversation across visible tabs.
    # Programmatic API callers without Fetch Metadata retain that contract.
    if body.view_id is None and (req.headers.get("sec-fetch-mode") or req.headers.get("sec-fetch-site")):
        raise d.Problem("CHAT_VIEW_REQUIRED", "Refresh this page to safely continue your conversation.")


@app.post("/api/chat/reset")
def reset(req: Request, body: ChatTarget):
    require_visible_browser_scope(req, body)
    with d.transaction() as db:
        u = d.identify(db, token(req), True)
        replay.reset(db, u, body.cart_id, token(req), body.view_id)
    return {"ok": True}


@app.post("/api/chat")
async def chat(req: Request, body: Message):
    from .agent import stream

    require_visible_browser_scope(req, body)
    u = person(req)
    throttle(("chat", u.id), 30)
    selection = body.selection.model_dump() if body.selection else None
    admission = replay.reserve(token(req), u, body.text, body.request_id, body.cart_id, body.view_id, selection)
    if isinstance(admission, d.Problem):
        raise admission
    return StreamingResponse(
        stream(
            app, token(req), u, body.text, body.request_id, body.cart_id,
            admission=admission, view_id=body.view_id, selection=selection,
        ),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no"},
    )


@app.get("/")
def home():
    if (d.ROOT / "dist/index.html").exists():
        return FileResponse(d.ROOT / "dist/index.html")
    return {"status": "Build the frontend with npm run build."}


app.mount("/assets", StaticFiles(directory=d.ROOT / "dist/assets", check_dir=False))
app.mount("/", transport)
