# P5 runtime shadow correction

Scope: default-OFF observation seam only. No activation, provider configuration,
commerce/state mutation API, migrations, deployment, or new approved action.
The existing graph remains authoritative and executes once.

## Admission and completion

* At a newly admitted, authorized cart and view, shadow-only read capture
  remains under the existing cart/admission lock. A protected savepoint isolates
  observation failures from the primary transaction. OFF does not call either
  capture helper and imports no observer module from the runtime seam.
* Previous displayed options acquire lineage only from the prior completed
  request's scoped durable reply, current generation/cart/view revisions, exact
  result id and ordered option ids, expiration and current personalization
  epoch. Missing/stale/foreign proof never creates a visible card.
* Current cart line facts include all bounded cart lines for internal
  compilation; model-facing presentation includes only actor-owned lines.
  Catalog facts are exact known candidates, explicitly not a complete menu;
  no guessed eligibility. Capture oversize or missing evidence skips shadow.
  Policy and membership use the actual cart revision (the existing authoritative
  shared revision), never invented independent counters.
* Existing financial pending authority never crosses into the detached observer:
  skip with redacted C4 evidence, retaining authoritative legacy flow. Nonfinancial
  pending is still subject to the reviewed P2 validators.
* Actual completed request/receipt and before/after cart facts are normalized
  under the existing completion lock. The observer is enqueued only after
  successful primary commit. Unknown operations or missing proof remain
  incomplete. Checkout tokens, raw prompt/evidence, actor ids, raw receipts,
  and compiled plans are not saved to the redacted telemetry sink.
* The observer uses a fixed pool, bounded queue and TTL; shutdown signals are
  independent of queue fullness. A stuck synchronous local mock cannot be
  forcefully interrupted, so a retiring worker consumes its fixed capacity
  and no replacement pool starts until that worker exits. Async work has
  bounded queue/job age; no wait on primary response path.

## Verification

Use isolated SQLite and synthetic local graph/ASGI tests; no real provider,
production DB or checkout orders. Independent regression suite exercises full
queue shutdown/restart, actual prior cards, current own lines, memory epoch,
default OFF and replay, observer-only cancellation after edit, financial token
privacy, actual before/after+receipt comparison, account/group isolation, stale
other-view cards, and successful deterministic mock comparison after upstream
typed contract fixes. See exact integration report for final combined-tree
results; old upstream P3's D-code quantity parsing is not a P5 defect or claimed
passing until the corrected P3 is applied.
