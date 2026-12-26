# TDD Evidence Report: P0/P1 Turn Contract and Pure Interpreter Adapter

## Source plan

Twiggy Genie Implementation Blueprint (26 Dec 2026), **P0 contract freeze + P1
strict pure interpreter adapter only**. No P2–P7 work, production route/state
integration, provider call, deployment, merge or activation was authorized or
performed.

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

## Task report

| Stage | Actually run command | Result / evidence |
|---|---|---|
| RED | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_contract.py tests/test_turn_interpreter.py` | Collection failed in both new test modules with `ImportError: cannot import name 'turn_types' from 'genie'` before implementation. |
| GREEN (focused) | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_contract.py tests/test_turn_interpreter.py` | `85 passed in 1.60s` on the final focused tree (after lint-only test deduplication). |
| Lint | `.venv\Scripts\python.exe -m ruff check genie evaluate.py tests scripts` | `All checks passed!` |
| Frontend build | `npm run build` | `tsc --noEmit && vite build` succeeded (`✓ built in 4.82s`); no frontend files changed. |
| Full regression | `.venv\Scripts\python.exe -m pytest -q` | `1289 passed in 862.98s (0:14:22)` (full suite executed before the lint-only test dedup/import-order edit; the final focused tree rerun after that edit is the `85 passed` row above). |

Implementation added:

- `genie/turn_types.py`: strict, frozen, extra-forbidding Pydantic contract
  (`ProposedTurnV1`, `Evidence`, act/target/patch unions, numeric domains,
  private minimal context) plus portable JSON schema and pinned canonical
  SHA-256 `e08708cd3c656238d07427f1a6efbefb675fd5d87663ed6de05a42dd4557b4cb`.
- `genie/turn_interpreter.py`: strict duplicate/trailing/size/non-finite/depth
  JSON decoding, single `propose_turn` envelope validation, NFKC/casefold
  occurrence-aware evidence grounding, exact-one-call injectable adapters
  (`MockAdapter`, `ReplayAdapter`, `NoProviderAdapter`) and sanitized typed
  failure/HTTP mapping.
- `docs/contracts/turn-v1.md`, `turn-v1.schema.json`, `turn-v1.examples.json`:
  frozen contract documentation, schema and 45-case fixture protocol (12 valid
  act/domain cases, 33 invalid parser/envelope/schema/evidence cases).

## Test specification

| # | Guarantee | Test file / test | Type | Result | Evidence |
|---|---|---|---|---|---|
| 1 | Schema document, canonical hash and fixture header are pinned | `tests/test_turn_contract.py::test_contract_hash_and_schema_are_pinned_to_reviewable_files` | contract | PASS | focused pytest run |
| 2 | Models are strict, frozen and reject unknown/authority fields | `test_models_are_strict_frozen_and_forbid_extra_fields` | unit | PASS | focused pytest run |
| 3 | Exact integer schema version, enums, act bounds and evidence safety are enforced | `test_schema_version_requires_exact_integer_one`, `test_required_fields_enums_and_act_bounds_are_enforced`, `test_evidence_bounds_roles_and_text_safety` | unit | PASS | focused pytest run |
| 4 | Keep/set/clear patches, numeric domains, budget pairing and target aliases are typed | `test_patch_semantics_are_explicit_and_clear_needs_evidence`, `test_numeric_domains_are_typed_and_not_coerced` | unit | PASS | focused pytest run |
| 5 | Minimal context is strict, bounded and private | `test_read_slot_provenance_and_minimal_context_are_strict_and_private` | unit | PASS | focused pytest run |
| 6 | Proposal schema exposes no executable/authority properties or methods | `test_proposal_schema_has_no_executable_or_authority_fields` | contract/schema | PASS | focused pytest run |
| 7 | Fixture protocol valid/invalid expectations match live decoder outcomes | `test_fixture_protocol_cases_are_valid_and_invalid_as_declared` | fixture/protocol | PASS | focused pytest run |
| 8 | Strict JSON rejects empty/malformed/trailing/duplicate/non-finite/deep/invalid-encoding/oversized output | `tests/test_turn_interpreter.py::test_strict_json_parser_rejects_ambiguous_or_hostile_text`, `test_oversized_wire_and_arguments_are_rejected_before_parsing`, `test_proposal_schema_failures_have_typed_codes`, `test_coercion_extra_missing_and_nonfinite_values_are_rejected` | unit/security | PASS | focused pytest run |
| 9 | Envelope requires one `propose_turn` call and types refusal/truncation/empty/wrong-function/multiple calls | `test_tool_envelope_failures_are_typed_and_never_fallback`, `test_malformed_json_in_arguments_does_not_salvage_valid_prefix` | unit/security | PASS | focused pytest run |
| 10 | Every nested evidence quote must ground in original text with normalization and occurrence semantics | `test_all_evidence_quotes_must_be_grounded_in_original_text`, `test_evidence_normalization_occurrence_and_all_nested_spans` | unit | PASS | focused pytest run |
| 11 | Hostile quoted text is inert and never echoed in failures | `test_hostile_quoted_text_is_inert_and_never_echoed_in_failure` | security | PASS | focused pytest run |
| 12 | Exactly one injected adapter call, no retries, typed provider/HTTP/configuration errors with sanitized messages | `test_interpret_turn_uses_one_injected_adapter_call_and_no_retry`, `test_provider_failures_map_to_typed_failures_without_raw_leak`, `test_classify_http_status_is_bounded_and_safe`, `test_unexpected_adapter_errors_and_failures_are_sanitized_and_not_retried`, `test_invalid_inputs_and_malformed_adapter_returns_are_typed` | integration/pure adapter | PASS | focused pytest run |
| 13 | Offline replay and no-provider adapters are deterministic with no network | `test_replay_and_no_provider_adapters_are_offline_and_deterministic`, `test_no_network_or_production_imports_in_pure_modules` | unit/static isolation | PASS | focused pytest run |

## Coverage and known gaps

- The pinned dev environment (`requirements-dev.txt`) has no `pytest-cov` /
  `coverage` module, so no numeric coverage percentage was measured or claimed.
  The two focused modules exercise every public failure code, parser branch,
  adapter mode and schema/fixture invariant listed above.
- Physical microphone/speech, two-device group testing, live provider latency,
  exact provider billing and hidden downstream P2+ behavior are unavailable and
  out of scope for P0/P1.
- The fixture `invalid_oversized_output` case intentionally carries a 9,000-byte
  argument string to prove size rejection before parsing.
- No production route, `agent.py`, provider configuration, database schema,
  migration, Render/Neon setting or deployed service was changed.

## Merge evidence

- Branch: `feat/turn-contract-p0-p1` based on merged `main`
  (`eec9fc50a18e84fe424b0ce9c65c302069fb7070`).
- Checkpoint commit summarizes RED collection failure -> GREEN focused tests ->
  lint and full-suite evidence; this report preserves the TDD sequence.
- **Not merged, not deployed, not activated.** Independent semantic (S) and
  integrity/safety (I) approval of the exact tree remains required before any
  further phase.
