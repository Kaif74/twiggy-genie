# TDD Evidence Report: P0/P1 Turn Contract and Pure Interpreter Adapter

## Source plan

Twiggy Genie Implementation Blueprint (26 Dec 2026), **P0 contract freeze + P1
strict pure interpreter adapter only**. This successor also addresses both
independent reviewers' HOLD findings on PR #33 reviewed head
`52040e5eab66a1904ab3d85bf1dccdf4764aff01`. No P2–P7 work, production route/state
integration, provider call, deployment, merge or activation was authorized or
performed. P2 draft PR #34 remains stacked on the prior P0/P1 head and is not
merged or extended until PR #33 has a frozen independently approved contract.

## User journeys

1. As a Twiggy maintainer, I want a versioned, hash-pinned, reviewable proposal
   contract with concrete valid/invalid fixtures, so downstream phases share one
   strict model-facing boundary.
2. As a server owner, I want model output decoded and evidence-checked by pure
   bounded code that never executes tools, authorizes writes, leaks private
   context or retries provider calls, so proposals remain untrusted data.
3. As an offline evaluator, I want deterministic mock/replay/no-provider adapters
   with typed sanitized failures, so tests and future shadow work require no live
   network or paid provider call.
4. As an independent reviewer, I want malformed/hostile inputs, corrupted typed
   instances, missing discriminators, wrong evidence roles, misleading positive
   fixtures and lost legacy browse filters to fail closed or be represented
   losslessly, without adding production behavior or a second P1 language grammar.

## Review-correction decisions (successor to `52040e5`)

1. **Strict JSON/wire decoding:** bounded integer parsing returns typed
   `number_too_large` (no uncaught Python 5000-digit `ValueError`); pre-parsed
   mapping/typed representations are explicitly trusted adapter inputs with the
   same size/depth/non-finite/integer-range/JSON-compatible shape/cycle checks
   (duplicate keys are only detectable in raw JSON); envelope validation requires
   exactly one assistant response with known consistent finish reason, allowed
   content, no refusal and one `propose_turn` call; all malformed inputs and
   malformed `InterpretationFailure` objects fail as sanitized typed failures
   without raw provider text.
2. **Deep immutability and revalidation:** validated collections are tuples and
   models revalidate nested instances (`revalidate_instances="always"`); typed
   proposals/failures/contexts from adapters or callers are never trusted by
   class identity (including `model_construct`/`model_copy`) and are converted
   to plain data and fully revalidated; the adapter receives a freshly validated
   defensive context snapshot, and invalid/corrupted contexts never reach it.
3. **Schema/evidence contract:** every discriminated act/patch/target/subject
   requires its `kind` discriminator in schema and local validation; evidence
   fields use field-specific typed role families; the portable schema, canonical
   SHA-256, docs and 51-case fixture protocol were regenerated together.
4. **Corrected positive fixtures:** `under 160` is exclusive
   (`maximum_inclusive=false`); budget change scope remains `unspecified` for
   later P2 clarification; `set_total` uses an explicit owned-line target instead
   of assuming a card is a cart line; target evidence refers to the target
   reference (`it`/`Dosa`) rather than action wording. Fixtures mean structural
   proposal validity only, never semantic acceptance, authorization or freshness.
5. **Browse behavior preservation:** typed cuisine/topic status, spice
   constraints (level/min/max), independent dish/restaurant rating bounds,
   cheapest-exclusion ranking semantics, excluded cheapest price and a bounded
   typed legacy residual now preserve prior `BrowseTask` fields losslessly;
   `docs/contracts/turn-v1.md` maps every legacy field to its contract
   representation.
6. **Scope stop line:** pure P0/P1 modules only; no production imports, routes,
   `agent.py`, pending/browse/commerce/policy changes, new provider calls, flags,
   database/migrations, frontend, deployment, state persistence or P2 refresh
   were performed in this correction.

## Task report

| Stage | Actually run command | Result / evidence |
|---|---|---|
| Original RED (P0/P1) | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_contract.py tests/test_turn_interpreter.py` | Collection failed in both modules with `ImportError: cannot import name 'turn_types' from 'genie'` before initial P0/P1 implementation. |
| Review-correction RED | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_contract_hardening.py` | `21 failed, 6 passed` on reviewed head `52040e5`; failures reproduced huge-integer crash, pre-parsed bypass, invalid envelopes, malformed failure crash, corrupted model trust, list mutation, context adapter mutation/extra field, missing schema discriminators, wrong evidence roles, misleading fixtures and lost browse filters. RED checkpoint `fd2d9ce`. |
| GREEN (focused P1) | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_contract.py tests/test_turn_interpreter.py tests/test_turn_contract_hardening.py` | `112 passed in 1.64s` on the corrected tree (including original 85 P0/P1 tests plus 27 new adversarial/hardening tests). |
| Lint | `.venv\Scripts\python.exe -m ruff check genie evaluate.py tests scripts` | `All checks passed!` |
| Frontend build | `npm run build` | `tsc --noEmit && vite build` succeeded (`✓ built in 4.49s`); no frontend files changed. |
| Full regression | `.venv\Scripts\python.exe -m pytest -q` | `1315 passed in 863.87s (0:14:23)` on the corrected committed implementation tree `2489bdd` (report update commit follows; no production behavior changes). |

Implementation changed only pure P0/P1 files and evidence:

- `genie/turn_types.py`: strict/frozen tuple-immutable models with nested
  revalidation; required discriminators; specialized evidence role classes;
  extended browse contract (`cuisine`, `topic_status`, `spice`, independent
  `dish_rating`/`restaurant_rating`, `ranking.exclude_cheapest`,
  `excluded_cheapest_price`, bounded `LegacyBrowseResidual` and extended
  provenance slots); new failure code `number_too_large`; canonical schema
  SHA-256 `7ef7805163e3e2a2aedbdc0d277df7372cd817fc2dfc0e99febcc290a351fe26`.
- `genie/turn_interpreter.py`: bounded integer parsing, pre-parsed mapping/JSON
  shape/size/depth/finite/cycle validation, strict assistant `propose_turn`
  envelope checks, full revalidation of typed proposals/failures/contexts,
  defensive context snapshot for adapters, sanitized typed failures for all
  malformed inputs/failure objects and no retry/network behavior.
- `docs/contracts/turn-v1.md`, `turn-v1.schema.json`, `turn-v1.examples.json`:
  regenerated schema/hash, corrected positive fixtures and 51 fixture cases (12
  valid, 39 invalid), structural-vs-semantic boundary and complete `BrowseTask`
  mapping table.
- `tests/test_turn_contract_hardening.py`: exact negative/retention regressions
  for each reviewer finding.

## Test specification

| # | Guarantee | Test file / test | Type | Result | Evidence |
|---|---|---|---|---|---|
| 1 | Schema document, canonical hash `7ef780...fe26` and fixture header are pinned together | `tests/test_turn_contract.py::test_contract_hash_and_schema_are_pinned_to_reviewable_files` | contract | PASS | focused pytest run |
| 2 | Models are strict, frozen, deeply immutable (tuple collections) and reject unknown/authority fields; copy/construct/revalidation bypasses fail | `test_models_are_strict_frozen_and_forbid_extra_fields`, `tests/test_turn_contract_hardening.py::test_deep_immutability_and_revalidation_prevent_list_and_copy_bypasses` | unit/security | PASS | focused pytest run |
| 3 | Exact integer schema version, enums, act bounds and evidence safety are enforced | `test_schema_version_requires_exact_integer_one`, `test_required_fields_enums_and_act_bounds_are_enforced`, `test_evidence_bounds_roles_and_text_safety` | unit | PASS | focused pytest run |
| 4 | Keep/set/clear patches, numeric domains, budget pairing and target aliases are typed | `test_patch_semantics_are_explicit_and_clear_needs_evidence`, `test_numeric_domains_are_typed_and_not_coerced` | unit | PASS | focused pytest run |
| 5 | Minimal context is strict, bounded, private and preserves legacy browse filters/independent ratings/spice/cheapest semantics | `test_read_slot_provenance_and_minimal_context_are_strict_and_private`, `test_browse_contract_represents_legacy_filter_families_and_mapping_is_documented` | unit/contract | PASS | focused pytest run |
| 6 | Proposal schema exposes no executable/authority properties or methods | `test_proposal_schema_has_no_executable_or_authority_fields` | contract/schema | PASS | focused pytest run |
| 7 | Fixture protocol valid/invalid expectations and corrected structural fixture semantics match live decoder | `test_fixture_protocol_cases_are_valid_and_invalid_as_declared`, `test_positive_fixtures_correct_misleading_semantics_and_target_evidence` | fixture/protocol | PASS | focused pytest run |
| 8 | Strict JSON rejects empty/malformed/trailing/duplicate/non-finite/deep/invalid-encoding/oversized/5000-digit integer output with typed failure in proposal and wire paths | `test_strict_json_parser_rejects_ambiguous_or_hostile_text`, `test_oversized_wire_and_arguments_are_rejected_before_parsing`, `test_huge_integer_is_typed_failure_in_proposal_json_and_wire_envelopes` | unit/security | PASS | focused pytest run |
| 9 | Pre-parsed dict envelopes/arguments enforce size/depth/finite/integer/JSON shape/cycles and never bypass validation | `test_preparsed_dict_inputs_enforce_size_depth_finite_json_shape_and_cycles` | security | PASS | focused pytest run |
| 10 | Envelope requires one assistant `propose_turn` call; role/finish/content/multiple/wrong/refusal/truncation failures typed | `test_tool_envelope_failures_are_typed_and_never_fallback`, `test_malformed_json_in_arguments_does_not_salvage_valid_prefix`, `test_invalid_mixed_or_nonassistant_envelopes_are_typed_failures`, `test_assistant_tool_call_with_empty_string_content_remains_accepted` | unit/security | PASS | focused pytest run |
| 11 | Every nested evidence quote grounds with normalization/occurrence; hostile quoted text inert/no leak | `test_all_evidence_quotes_must_be_grounded_in_original_text`, `test_evidence_normalization_occurrence_and_all_nested_spans`, `test_hostile_quoted_text_is_inert_and_never_echoed_in_failure` | unit/security | PASS | focused pytest run |
| 12 | Exactly one injected adapter call/no retry; provider/HTTP/config errors sanitized; malformed typed failure objects and corrupted proposals fail safely without leak | `test_interpret_turn_uses_one_injected_adapter_call_and_no_retry`, `test_provider_failures_map_to_typed_failures_without_raw_leak`, `test_unexpected_adapter_errors_and_failures_are_sanitized_and_not_retried`, `test_invalid_inputs_and_malformed_adapter_returns_are_typed`, `test_malformed_typed_failure_objects_fail_safely_without_raw_leak`, `test_corrupted_typed_proposals_are_revalidated_not_trusted` | integration/pure adapter | PASS | focused pytest run |
| 13 | Adapter receives only a freshly revalidated defensive minimal-context snapshot; mutated/corrupted contexts never reach it and caller collections stay unchanged | `test_adapter_receives_only_revalidated_defensive_context_and_never_bad_context` | unit/security | PASS | focused pytest run |
| 14 | Published schema requires every discriminator and matches decoder/fixtures | `test_schema_requires_all_discriminators_and_matches_decoder_fixtures` | contract/schema | PASS | focused pytest run |
| 15 | Field-specific evidence roles are enforced by models, decoder and schema | `test_field_specific_evidence_roles_are_enforced_in_models_decoder_and_schema` | unit/security | PASS | focused pytest run |
| 16 | Offline replay/no-provider adapters deterministic; no network or production imports/references | `test_replay_and_no_provider_adapters_are_offline_and_deterministic`, `test_no_network_or_production_imports_in_pure_modules` | unit/static isolation | PASS | focused pytest run |

## Coverage and known gaps

- The pinned dev environment (`requirements-dev.txt`) has no `pytest-cov` /
  `coverage` module, so no numeric coverage percentage was measured or claimed.
  Focused tests exercise every public failure code including `number_too_large`,
  parser branches, pre-parsed mapping limits, envelope variants, adapter modes,
  schema/discriminator parity, role families, fixture semantics and static
  isolation.
- Pre-parsed mappings/instances are explicitly trusted adapter representations:
  duplicate JSON keys cannot be represented after parsing; raw provider JSON
  text/bytes remain the untrusted path with duplicate-key rejection. The exact
  contract boundary and limitations are documented in `docs/contracts/turn-v1.md`.
- Physical microphone/speech, two-device group testing, live provider latency,
  exact provider billing and hidden downstream P2+ behavior are unavailable and
  out of scope for P0/P1. P2 draft PR #34 was intentionally not refreshed or
  extended in this correction.
- No production route, `agent.py`, pending/browse/commerce/policy/checkout/auth
  code, provider configuration, database schema, migration, Render/Neon setting,
  frontend or deployed service was changed. No paid calls or real orders occurred.

## Merge evidence

- Branch: `feat/turn-contract-p0-p1` based on merged `main`
  (`eec9fc50a18e84fe424b0ce9c65c302069fb7070`), original PR #33 reviewed head
  `52040e5eab66a1904ab3d85bf1dccdf4764aff01`.
- Review-correction RED checkpoint: `fd2d9ce` (`test: add P0/P1 adversarial
  contract boundary reproducers`).
- Review-correction implementation commit: `2489bdd` (`fix: harden P0/P1 contract
  boundary and decoder`). Full local regression `1315 passed in 863.87s`,
  focused `112 passed`, Ruff clean and production `npm run build` passed on this
  tree; hosted CI is checked after pushing this report commit to PR #33.
- **Not merged, not deployed, not activated.** Independent semantic (S) and
  integrity/safety (I) approval of the exact successor tree remains required
  before any further phase. P2 draft PR #34 remains untouched on the prior head.

## Narrow second review correction (successor to c3ab024)

The first corrected remote head c3ab024 still had seven independently reproduced
integrity failures and seven clear-role schema mismatches plus one residual
venue text guard failure. This revision changes no production routes, state,
policy, commerce, database, frontend, provider configuration, or deployment.

- Bounded typed-to-plain traversal checks every model and container for cycle and
  depth, total visits, extras and invalid shapes before revalidation. Shared
  acyclic references remain valid.
- Non-string failure code/stage and non-null legacy function_call data fail
  closed; invalid Unicode in raw and parsed string/key values fails consistently.
- Clear role restrictions are represented by typed slot-specific schema branches;
  permitted roles unchanged. New canonical SHA-256: 04e883430340b69c9c8beb815dc3f9449a6d31e69dacde60bc9c2f1f182b2e9e.
- All residual venue names use the same control-character guard. Canonical server
  legacy context is retained in the caller; the adapter gets public typed slots,
  not LegacyBrowseResidual. This is a pure injected boundary, not provider activation.
- Regression checks are in tests/test_turn_boundary_review.py. Independent
  re-review and exact corrected full-suite gates are required before merging.
