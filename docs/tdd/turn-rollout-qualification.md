# Offline turn qualification and CI reporting

The default-off test suite and activation qualification are separate. Passing
reply/cart/receipt parity means the observer did not perturb the legacy flow;
it does **not** establish that either interpretation satisfies the user's task.
Mocked typed decisions also do not establish DeepSeek interpretation quality.

## Reproduced baseline

On the exact post-merge tree `22e036e6e372fe5c6d331961e488b484c7f657bf`,
the existing behavioral CLI returned exit 2: 53 paired turns in 22 families,
all reply/state parity checks green; 41 legacy task passes, two failures and ten
unscored; comparison 11 equivalent, 22 C2, ten legacy-correct/new-miss, four C4,
six intentionally not observed. No outbound calls or quota changes. The explicit
effect failure was the disabled clear-cart goal. The old ledger does not record
per-turn validity, so an invalid-input count cannot be inferred from it.

## Reports and gates

CI saves the ledger from the full test run and fails when the offline qualification gate is on hold. The report command itself writes a summary without issuing a release decision.

```sh
python scripts/turn_scenario_runner.py --report-ledger path/to/ledger.json
```

The paired run exercises full routing with and without the detached observer. It compares the same synthetic tasks against independent semantic checks. The raw plan comparison is retained. Acknowledgements require proof of preserved browse context. The history route must prove that an empty account received no invented suggestions. Food declarations require the exact policy delta and receipt with unchanged profile and items. A failed check, missing proof or safety discrepancy blocks qualification.

The clear scenario preserves all lines on the initial request. A separate confirmation must empty both personal carts, retain restrictions, invalidate previews and replay without another mutation. Historical evidence without the confirmed operation remains on hold.

The explicit local qualification command (and the separately dispatched
**Offline turn qualification** workflow) runs the real isolated behavioral
harness in a fresh subprocess:

```sh
python scripts/turn_scenario_runner.py --behavioral --output ledger.json
```

Exit 0 means the offline qualification criteria passed; exit 2 is a quality
HOLD; exit 1 indicates execution/evidence failure. A HOLD still writes the
ledger and its independently computed summary. A failed manual workflow
retains evidence.

The report separates parity, legacy and candidate task pass/fail/unscored,
missing/invalid observations, intended nonobservations and fault controls,
effect and safety checks, comparator categories, provider/quota attempts, and
independently scored positive read and hypothetical-write controls. Per-turn
metadata and oracle checks are necessary: old incomplete evidence does not
count as zero invalid inputs or successful candidate decisions. Duplicate or
inadequate coverage, mismatches, unresolved comparisons, explicit unmet future
goals and missing evidence hold qualification even if aggregate flags are green.
Required effect-check names, scenario-specific replay/reset/financial skips,
exact observed provider failures, nonempty decision reasons, independently
derived aggregate counters and actual-read/exact-hypothetical-write positive
controls are checked against the ledger. An unrelated or blocked action is not
a positive control. The CLI exposes the strict final quality/qualification
bits at top level and preserves the original harness quality bit separately.
The four current financial skip controls must all be observed as safely
skipped; a completed hypothetical plan cannot replace that control.
The two deliberate provider-failure controls are counted separately; they
never count as successful candidate decisions. Report-only output is a
measurement, not an authorization.

All runs remain offline, synthetic, no real orders, no deployment and no
production flag changes. Even a passing offline report leaves
`activation_qualified: false`. Real staging adapter quality, held-out
multilingual conversations, rollout/rollback, latency and authorization must
be qualified separately.
