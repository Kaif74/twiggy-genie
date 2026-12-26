"""Executable offline P4 scenario runner emitting a zero-live ledger."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genie import turn_scenarios


class OfflineGuard:
    def __init__(self):
        self.attempts = 0
        self.changes = 0

    def deny_outbound(self, *args, **kwargs):
        self.attempts += 1
        raise RuntimeError("Offline scenario runner denied an outbound request.")

    def deny_quota(self, *args, **kwargs):
        self.changes += 1
        raise RuntimeError("Offline scenario runner denied a quota reservation.")


def run(*, seed: int, base_time: float) -> dict:
    guard = OfflineGuard()
    originals = []
    try:
        for target, attr in (
            (socket, "socket"),
            (socket, "create_connection"),
            (urllib.request, "urlopen"),
        ):
            originals.append((target, attr, getattr(target, attr)))
            setattr(target, attr, guard.deny_outbound)
        import httpx
        for cls in (httpx.Client, httpx.AsyncClient):
            originals.append((cls, "send", cls.send))
            cls.send = guard.deny_outbound
        from genie import intent, quota
        originals.append((quota, "reserve_chat_request", quota.reserve_chat_request))
        quota.reserve_chat_request = guard.deny_quota
        originals.append((intent, "reserve_model_request", intent.reserve_model_request))
        intent.reserve_model_request = guard.deny_quota
        return turn_scenarios.run_scenario_suite(
            seed=seed,
            base_time=base_time,
            outbound_guard=guard,
            quota_guard=guard,
        )
    finally:
        for target, attr, original in reversed(originals):
            setattr(target, attr, original)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--base-time", type=float, default=1_700_000_000.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ledger = run(seed=args.seed, base_time=args.base_time)
    text = json.dumps(ledger, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
    print(text)
    if not all(item["passed"] for item in ledger["results"]):
        return 1
    measured = ledger["measured"]
    if measured["attempted_outbound_calls"] != 0 or measured["quota_changes"] != 0:
        return 1
    if measured["provider_calls"] != 0 or measured["live_model_calls"] != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
