"""Reserve a model attempt before making an outbound chat request."""

import os

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from . import db as d


class QuotaExceeded(Exception):
    pass


def _limit(name, default):
    try:
        return max(0, int(os.getenv(name, default)))
    except ValueError:
        return 0


def reserve_chat_request(user_id):
    # The global row serializes reservations. Any rejected limit rolls back
    # the entire transaction. No lock is held while waiting for DeepSeek.
    insert = sqlite_insert if d.sqlite else pg_insert
    user = d.digest(user_id)
    with d.transaction() as db:
        for scope, seconds, reason, limit in (
            ("global", 86400, "daily", _limit("MODEL_DAILY_LIMIT", 1000)),
            ("day:" + user, 86400, "user_daily", _limit("MODEL_USER_DAILY_LIMIT", 50)),
            ("minute:" + user, 60, "user_minute", _limit("MODEL_USER_MINUTE_LIMIT", 5)),
        ):
            db.execute(
                insert(d.ModelQuota)
                .values(scope=scope, window=0, used=0)
                .on_conflict_do_nothing(index_elements=["scope"])
            )
            row = db.get(d.ModelQuota, scope, with_for_update=True)
            if scope == "global":
                now = int(d.now())
            window = now // seconds
            if row.window < window:
                row.window, row.used = window, 0
            if row.used >= limit:
                raise QuotaExceeded(reason)
            row.used += 1
