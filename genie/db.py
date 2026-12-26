"""Persistent records, transactions and the immutable catalogue."""

import hashlib
import json
import os
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from argon2 import PasswordHasher
from dotenv import load_dotenv
from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    Integer,
    create_engine,
    event,
    func,
    select,
)
from sqlalchemy import Column as C
from sqlalchemy import ForeignKey as FK
from sqlalchemy import String as S
from sqlalchemy.orm import DeclarativeBase, Session

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
URL = os.getenv("DATABASE_URL", "sqlite:///twiggy.db")
for prefix in ("postgres://", "postgresql://"):
    if URL.startswith(prefix):
        URL = "postgresql+psycopg://" + URL[len(prefix) :]
engine = create_engine(URL, pool_pre_ping=True, hide_parameters=True)
sqlite = engine.dialect.name == "sqlite"
if sqlite:

    @event.listens_for(engine, "connect")
    def sqlite_start(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=15000")


def uid():
    return secrets.token_urlsafe(18)


def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()


hasher = PasswordHasher()


def now():
    return time.time()


class Base(DeclarativeBase):
    pass


class ModelQuota(Base):
    __tablename__ = "model_quota"
    scope = C(S, primary_key=True)
    window = C(Integer, nullable=False)
    used = C(Integer, nullable=False)


def pk():
    return C(S, primary_key=True, default=uid)


def ref(table):
    return C(S, FK(table + ".id"), nullable=False, index=True)


def obj():
    return C(JSON, nullable=False, default=dict)


class User(Base):
    __tablename__ = "users"
    id = pk()
    email = C(S, unique=True)
    password = C(S)
    name = C(S, nullable=False)
    kind = C(S, nullable=False)
    profile = obj()
    preferences = obj()
    version = C(Integer, default=1)
    created = C(Float, default=now)


class Token(Base):
    __tablename__ = "tokens"
    id = C(S, primary_key=True)
    owner = ref("users")
    expires = C(Float, index=True)
    scope = C(S)


class Restaurant(Base):
    __tablename__ = "restaurants"
    id = C(S, primary_key=True)
    city = C(S, index=True)
    is_open = C(Boolean, nullable=False)
    facts = obj()


class Dish(Base):
    __tablename__ = "dishes"
    id = C(S, primary_key=True)
    restaurant_id = ref("restaurants")
    price = C(Integer, nullable=False)
    facts = obj()


class Cart(Base):
    __tablename__ = "carts"
    id = pk()
    owner = ref("users")
    group = C(Boolean, default=False)
    revision = C(Integer, default=0)
    rules = obj()
    extra = C(Integer)
    challenge = obj()
    invite = C(S, unique=True)
    expiry = C(Float)
    closed = C(Boolean, default=False)


class Member(Base):
    __tablename__ = "members"
    cart = C(S, FK("carts.id"), primary_key=True)
    user = C(S, FK("users.id"), primary_key=True)
    restrictions = C(JSON, nullable=True)


class Line(Base):
    __tablename__ = "cart_items"
    id = pk()
    cart = ref("carts")
    contributor = ref("users")
    dish = ref("dishes")
    quantity = C(Integer, nullable=False)
    shared = C(Boolean, default=False)


class Preview(Base):
    __tablename__ = "previews"
    id = C(S, primary_key=True)
    cart = ref("carts")
    owner = ref("users")
    snapshot = obj()
    expires = C(Float)
    second = C(S)
    stage = C(S)


class Order(Base):
    __tablename__ = "orders"
    id = pk()
    owner = ref("users")
    checkout = C(S, FK("previews.id"), unique=True, nullable=False)
    snapshot = obj()
    created = C(Float, default=now)
    cancelled = C(Float)
    speed = C(Float, default=1.0)
    receipt = C(S)


class Chat(Base):
    __tablename__ = "conversations"
    id = pk()
    owner = ref("users")
    state = obj()
    busy = C(Float, default=0.0)
    revision = C(Integer, default=0)
    last_id = C(S)
    reply = obj()
    # Reset clears ephemeral state, not the identity of past requests.
    generation = C(Integer, nullable=False, default=1)
    active_request = C(S)


class ChatRequest(Base):
    __tablename__ = "chat_requests"
    id = C(S, primary_key=True)  # hash of actor, canonical cart and client request ID
    owner = ref("users")
    cart = ref("carts")
    # Immutable hashed visible-chat key for new reservations. Legacy rows
    # have no reconstructible per-view ownership and remain null.
    chat_scope = C(S, nullable=True)
    payload_hash = C(S, nullable=False)
    generation = C(Integer, nullable=False)
    revision = C(Integer, nullable=False)
    lease = C(S, unique=True)  # hash of per-turn internal bearer, never the raw secret
    status = C(S, nullable=False)
    created = C(Float, nullable=False, default=now)
    reply_expires = C(Float)
    reply = C(JSON(none_as_null=True), nullable=True)
    cart_revision = C(Integer)


class ChatActionReceipt(Base):
    __tablename__ = "chat_action_receipts"
    id = C(S, primary_key=True)
    request = ref("chat_requests")
    operation = C(S, nullable=False)
    payload_hash = C(S, nullable=False)
    outcome = C(S, nullable=False)
    # Optional capability issued by this exact fenced commerce transaction.
    # Store only its digest, never an approval token or a new authority.
    capability_kind = C(S, nullable=True)
    capability_hash = C(S, nullable=True, index=True)
    created = C(Float, nullable=False, default=now)


class Problem(Exception):
    def __init__(self, code, msg, status=409, **details):
        self.status = status
        self.body = {"ok": False, "code": code, "message": msg, **details}
        super().__init__(msg)


@contextmanager
def transaction(write=True):
    with Session(engine, expire_on_commit=False) as db:
        if write and sqlite:
            db.connection().exec_driver_sql("BEGIN IMMEDIATE")
        yield db
        db.commit()


def issue(db, user, scope="web"):
    raw = secrets.token_urlsafe(32)
    db.add(
        Token(
            id=digest(raw),
            owner=user.id,
            scope=scope,
            expires=now() + (86400 if scope == "eval" else 7 * 86400),
        )
    )
    return raw


def identify(db, raw, web=False):
    token = db.get(Token, digest(raw or ""))
    if not token or token.expires <= now() or (web and token.scope != "web"):
        raise Problem("UNAUTHORIZED", "Sign in again.", 401)
    return db.get(User, token.owner)


def make_user(db, profile, kind="eval", name="Guest", email=None, password=None):
    user = User(
        profile=profile,
        kind=kind,
        name=name,
        email=email,
        password=hasher.hash(password) if password else None,
    )
    db.add(user)
    db.flush()
    db.add(Cart(id=user.id, owner=user.id))
    db.flush()
    return user, issue(db, user, "eval" if kind == "eval" else "web")


def seed():
    with transaction() as db:
        for tbl, fn, count, fields in [
            (Restaurant, "restaurants", 120, ["id", "city", "is_open"]),
            (Dish, "dishes", 3000, ["id", "restaurant_id", "price"]),
        ]:
            existing = db.scalar(select(func.count()).select_from(tbl))
            if existing == count:
                continue
            if existing:
                raise RuntimeError(f"Partial {fn} import. Restore a known seed.")
            items = json.loads(
                (ROOT / "data" / (fn + ".json")).read_text(encoding="utf8")
            )
            if len(items) != count or len({x["id"] for x in items}) != count:
                raise ValueError(fn)
            db.execute(
                tbl.__table__.insert(),
                [dict(facts=x, **{k: x[k] for k in fields}) for x in items],
            )
    with transaction(False) as db:
        for row in db.scalars(select(Restaurant).order_by(Restaurant.id)):
            REST[row.id] = row.facts
        for row in db.scalars(select(Dish).order_by(Dish.id)):
            DISH[row.id] = row.facts
    for city in sorted({x["city"] for x in REST.values()}):
        subset = [r for r in REST.values() if r["city"] == city]
        CENTRES[city] = [
            sum(r[k] for r in subset) / len(subset) for k in ("lat", "lng")
        ]


REST = {}
DISH = {}
CENTRES = {}
