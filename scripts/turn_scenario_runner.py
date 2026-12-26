"""Offline P4 classifier smoke or actual isolated graph differential ledger."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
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


def run_behavioral(*, output: Path | None = None) -> int:
    """Run the actual synthetic ASGI/MCP oracle test in a fresh subprocess.

    The repository test harness owns an isolated temporary SQLite database
    and explicitly removes all model/provider settings. Never use a database
    or provider inherited from the calling shell. No real order confirmation.
    """
    env = dict(os.environ)
    for key in (
        "DATABASE_URL", "TWIGGY_REPLAY_TEST_POSTGRES", "GENIE_BASE_URL",
        "GENIE_MODEL", "GENIE_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
        "DEEPSEEK_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY",
        "MODEL_REQUEST_BUDGET", "EVAL_MODEL", "GENIE_CONTEXTUAL_REPLIES",
        "GENIE_TURN_OBSERVER", "GENIE_TURN_READS",
    ):
        env.pop(key, None)
    env.update(PYTHON_DOTENV_DISABLED="1", WEATHER="off", SIM_SPEED="1")
    with tempfile.TemporaryDirectory(prefix="twiggy-p4-oracle-") as tmp:
        ledger_path = Path(tmp) / "ledger.json"
        env["TWIGGY_BEHAVIORAL_LEDGER"] = str(ledger_path)
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests/test_turn_behavioral_oracles.py",
             "-p", "no:cacheprovider"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False,
        )
        if proc.returncode or not ledger_path.exists():
            # Do not echo raw request/user state or exception traces into a
            # telemetry stream. The pytest test can be run locally for detail.
            print(json.dumps({
                "measurement_scope": "actual_isolated_graph_mcp_differential",
                "passed": False, "reason": "behavioral_test_failed",
                "exit_code": proc.returncode,
            }, sort_keys=True))
            return 1
        ledger = json.loads(ledger_path.read_text("utf8"))
        text = json.dumps(ledger, sort_keys=True, indent=2)
        if output:
            output.write_text(text + "\n", encoding="utf8")
        print(text)
    return 0 if ledger.get("quality_gate_pass") is True else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--base-time", type=float, default=1_700_000_000.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--behavioral", action="store_true",
                        help="execute actual isolated graph/MCP differential journeys")
    args = parser.parse_args()
    if args.behavioral:
        return run_behavioral(output=args.output)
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
