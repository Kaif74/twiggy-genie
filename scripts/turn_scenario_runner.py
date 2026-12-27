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
from scripts.turn_qualification import SCOPE, markdown_summary, summarize_behavioral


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


def _emit_document(document, output=None):
    text = json.dumps(document, sort_keys=True, indent=2)
    if output:
        output.write_text(text + "\n", encoding="utf8")
    print(text)


def _emit_markdown(summary, destination):
    if destination:
        with destination.open("a", encoding="utf8") as handle:
            handle.write(markdown_summary(summary))


def _failed_behavioral(reason, *, output=None, markdown=None, exit_code=None):
    # Even an interrupted run leaves a truthful, sanitized failure artifact.
    document = {
        "measurement_scope": SCOPE,
        "quality_gate_pass": False,
        "qualification_gate_pass": False,
        "activation_qualified": False,
        "reason": reason,
        "exit_code": exit_code,
    }
    _emit_document(document, output)
    if markdown:
        with markdown.open("a", encoding="utf8") as handle:
            handle.write("## Twiggy offline qualification: evidence unavailable\n\n")
            handle.write("No successful qualification is established.\n")
    return 1


def report_behavioral(path: Path, *, output: Path | None = None, markdown: Path | None = None) -> int:
    """CI reporting only: preserve HOLD without failing ordinary default-off checks."""
    try:
        ledger = json.loads(path.read_text("utf8"))
        summary = summarize_behavioral(ledger)
    except (OSError, ValueError, TypeError):
        return _failed_behavioral("behavioral_ledger_invalid", output=output, markdown=markdown)
    _emit_document(summary, output)
    _emit_markdown(summary, markdown)
    return 0


def run_behavioral(*, output: Path | None = None, markdown: Path | None = None) -> int:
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
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests/test_turn_behavioral_oracles.py",
                 "-p", "no:cacheprovider"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return _failed_behavioral("behavioral_execution_unavailable", output=output, markdown=markdown)
        if not ledger_path.exists():
            # Do not echo raw request/user state or exception traces into a
            # telemetry stream. The pytest test can be run locally for detail.
            return _failed_behavioral(
                "behavioral_test_failed", output=output, markdown=markdown, exit_code=proc.returncode,
            )
        try:
            ledger = json.loads(ledger_path.read_text("utf8"))
            summary = summarize_behavioral(ledger)
        except (OSError, ValueError, TypeError):
            return _failed_behavioral(
                "behavioral_ledger_invalid", output=output, markdown=markdown, exit_code=proc.returncode,
            )
        if proc.returncode:
            summary["qualification_gate_pass"] = False
            summary["hold_reasons"].append("behavioral_test_failed")
        ledger["qualification_summary"] = summary
        ledger["harness_quality_gate_pass"] = summary["harness_quality_gate_pass"]
        ledger["qualification_gate_pass"] = summary["qualification_gate_pass"]
        ledger["quality_gate_pass"] = summary["qualification_gate_pass"]
        ledger["activation_qualified"] = False
        _emit_document(ledger, output)
        _emit_markdown(summary, markdown)
    if proc.returncode:
        return 1
    return 0 if summary["qualification_gate_pass"] else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--base-time", type=float, default=1_700_000_000.0)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--behavioral", action="store_true",
                      help="execute actual isolated graph/MCP qualification; exit 2 on HOLD")
    mode.add_argument("--report-ledger", type=Path,
                      help="summarize existing synthetic evidence without qualifying activation")
    parser.add_argument("--summary-markdown", type=Path,
                        help="append a count-only behavioral report (e.g. GitHub step summary)")
    args = parser.parse_args()
    if args.behavioral:
        return run_behavioral(output=args.output, markdown=args.summary_markdown)
    if args.report_ledger:
        return report_behavioral(args.report_ledger, output=args.output, markdown=args.summary_markdown)
    if args.summary_markdown:
        parser.error("--summary-markdown requires --behavioral or --report-ledger")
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
