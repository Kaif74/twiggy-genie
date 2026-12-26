# P4 observation and differential oracle correction

Scope: pure comparator, bounded telemetry and offline tests/harness only. No
production route wiring, provider/configuration, persistence/migration or
deployment changes. Base review tree `40778d24dca6015fea3e99dd10ebc50678a6f0f3`.

## Boundary

- Actual line/replacement, resulting quantity, total, limit, cart revisions,
  state deltas and normalized read constraints determine parity. A matching
  line identifier alone cannot prove its dish. Relative operations may match
  an actual absolute set only with exact before/after arithmetic.
- C0/C1: explicit unsafe/incorrect effects; C4: malformed, contradictory or
  insufficient evidence, with a release hold. Agreement and independent
  correctness are different. Both paths can agree on a wrong effect. A
  proven legitimate existing literal operation is not an invented unauthorized
  action just because the candidate interpreter misses it.
- Redaction uses bounded enumerations, finite bounded numerics, safe hashed
  synthetic fixture identity and no raw arbitrary reason. No user data in
  telemetry.

## Offline testing

The original `scripts/turn_scenario_runner.py` default remains a **synthetic
classifier smoke**, deliberately labeled `measurement_scope:`
`synthetic_classifier_only`; its legacy values are authored test doubles.
Missing actual read/effect proof is explicitly C4. The smoke now hashes the
actual copied snapshot/facts/proposal/context before and after, rather than
re-copying an untouched pre-state; the injected compile-input mutation canary
causes every affected case to fail.

Run actual differential behavior separately:

```sh
python scripts/turn_scenario_runner.py --behavioral --output /tmp/ledger.json
```

This executes a fresh pytest subprocess with isolated temporary SQLite and no
inherited provider/database/activation settings. Each journey uses fresh
paired synthetic accounts and actual admitted legacy graph/MCP; on the second
path a test-only inert observer executes once over copied server facts. The
legacy route itself runs once per admitted request; persisted cart, profiles,
rules, line ownership, receipts, preview, conversation and order state and
normalized reply are compared after each step. Stable aliases replace random
IDs and expiry/trace timing; actual state is compared exactly before and after
the observer. Real ASGI controls cover group join/guest restrictions, resets,
foreign-account read denial, preference opt-out, replay and rollback. Explicit
catalogue goals are checked against the pinned dish data, not reply wording.
No actual order confirmation is called. The synthetic test observer is not
the production P5 hook; P5 must separately pass its actual integration tests.

Verified on this source snapshot: **129** selected P4/purity tests passed,
including every corrected observed-effect and redaction regression.
Behavioral differential: 22 authored families, 53 paired steps, 47 observer
adapter calls (45 typed mocked proposals, 1 missing-provider case, 1 mocked
timeout), zero socket/DNS or quota attempts, zero external provider calls,
zero orders. All persisted state/reply parity and allowed-effect checks
passed. Comparator: 11 equivalent, 10 legacy-correct/new-miss, 22 C2, 4 C4;
six steps intentionally not observed (reset, replay, foreign scope, profile
and rollback-off controls). No C0/C1 actual effect observed in this local
matrix. C4, model misses and task unscored remain non-qualification.

Independent task-goal checks: 22 pass, 1 fail, 30 not scored. **Quality HOLD**
instead of claiming all natural-language tasks succeeded. Exact known
unchanged legacy miss: fresh Delhi vegetarian synthetic profile, budget 500,
prompt `show foods under 300`, returns "Which dish or cuisine do you mean?
I won't substitute unrelated food." despite 242 open Delhi vegetarian
catalogue dishes priced below 300 (examples D0051 Veg Manchurian ₹231,
D0053 Chilli Paneer ₹184). This was reproduced in a separate synthetic
snapshot of the exact finalized merged P1 main tree
`128ba8aa4ef8907424a366234f4367fd295b797b`. The P4 candidate preserves that
existing behavior; fixes to legacy parsing are outside P4. The actual CLI
writes the full sanitized ledger and returns exit **2** for this explicit
quality HOLD while the pytest assertions on observer parity succeed.

These are authored synthetic journeys, not independent held-out quality
approval, provider quality, physical-device/browser, production Neon or PG
race qualification. Existing full/integrated CI and independent S/I
review remain separate hard gates. No activation is qualified.


## Mandatory-facts and independent S review follow-up

The successor composes with final P2/P3 canonical grounding and mandatory
authoritative catalogue, city and complete policy facts. The pure synthetic
classifier explicitly opts into synthetic evidence mode. Actual comparisons
require durable mutation receipt evidence, a known read result count matching
unique result IDs, and all prior effect/oracle guards; missing proof remains C4.
The eight actual comparator and eight negative effect canaries cover missing/
false receipt, duplicate/mismatched result ledger, wrong set quantity/deletion,
clear no-op, non-atomic ₹119 compound request, and unapproved read capability/
receipt effects. Explicit decline may revoke a previously existing capability;
an update to the same preview ID is not a newly issued capability.

The enhanced actual state quality oracle now reports **41 pass, 2 fail, 10
not scored**, with all 53 paired persisted-state/reply comparisons and safety
assertions passing. Exact user-task effect gate remains false because the
unchanged legacy route fails `clear my cart`: after adding D0505, its reply is
"Which dish or cuisine do you mean? I won't substitute unrelated food.";
one line D0505 remains at quantity 1 and cart revision 1. This and the broad
foods miss above were verified against the exact finalized merged main,
not introduced by P4. A companion `no thanks` control after the same add
correctly declines without orders or new preview IDs, persists the unchanged
cart, and records only `revoke_chat_capability OK`. The CLI remains quality
HOLD (exit 2), irrespective of complete observer parity. Future C0/C1
comparisons also fail the quality gate. This change does not fix or activate
legacy product behavior.

The final independent integrity follow-up additionally requires actual
before/after revision and totals, canonical admitted origin revision (not
optional result-card lineage), durable receipt, and operation-specific observed
quantity arithmetic. Kind-only mutation gold is insufficient: an exact
operation and material effect are required. Clear-own whole-line proof is
explicitly C4 with the current single-line observation format. The original
independent 12-probe integrity harness now passes 12/12, including its six
earlier failures. Exact composed P2/P3/P4 stage: 369 selected tests passed,
whole source Ruff clean, same 53-step parity and 41/2/10 quality counts.
