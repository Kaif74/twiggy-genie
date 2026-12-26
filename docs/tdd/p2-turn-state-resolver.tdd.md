# TDD Evidence Report: P2 Pure Dialogue-State and Referent Resolver

## Source plan

Twiggy Genie Implementation Blueprint (26 Dec 2026), **P2 state/reference
resolver only**: pure `ImmutableTurnContext` projection and inert state/referent
reducer in `genie/turn_context.py` and `genie/state_resolver.py`, with pure
tests. P0/P1 remains frozen at PR #33 / commit `52040e5`; P3–P7, route/agent
integration, provider calls, persistence, migrations, merge, deployment and
external publication were not authorized or performed.

## User journeys

1. As a Twiggy maintainer, I want legacy `Chat.state` projected into a strict,
   frozen, immutable context without mutating persisted data, so the resolver
   can consume one bounded snapshot instead of a second writable state store.
2. As a server owner, I want exact alias/card/line references and existing v2
   pending capabilities preserved with server generation/revision/epoch
   authority, so stale, foreign, ambiguous, expired or disabled-memory
   references clarify or refresh instead of choosing a first card or granting
   authority.
3. As a reviewer, I want new nonfinancial v3 clarifications proposed as inert
   data only (question ID, validated partial fields/provenance, scoped
   candidates, required field, bounded TTL/attempts), so missing budget
   scope/amount or ambiguous cards/lines can be asked later without persistence
   or approval tokens.
4. As an offline tester, I want pure deterministic read/refine/ack/decline/
   read-offer/budget/referent behavior with no DB/MCP/FastAPI/LangGraph/network/
   provider imports, so P2 can be verified with zero paid calls or writes.

## Task report

| Stage | Actually run command | Result / evidence |
|---|---|---|
| RED | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_context.py tests/test_state_resolver.py` | Collection failed in both new test modules: `ModuleNotFoundError: No module named 'genie.turn_context'` and `ModuleNotFoundError: No module named 'genie.state_resolver'` (2 collection errors). RED checkpoint commit `7f9c4f7`. |
| GREEN (focused P1+P2) | `.venv\Scripts\python.exe -m pytest -q tests/test_turn_contract.py tests/test_turn_interpreter.py tests/test_turn_context.py tests/test_state_resolver.py` | `165 passed in 2.49s` on the final focused tree (includes all 7 v3 kinds, v2 shape roundtrip, decline/negation cleanup, purity/isolation, and P1 contract/interpreter regression tests). |
| Lint | `.venv\Scripts\python.exe -m ruff check genie evaluate.py tests scripts` | `All checks passed!` |
| Frontend build | `npm run build` | `tsc --noEmit && vite build` succeeded (`✓ built in 9.67s`); no frontend files changed. |
| Full regression | `.venv\Scripts\python.exe -m pytest -q` | `1368 passed in 910.48s (0:15:10)` on the final committed P2 tree (`1ac1e2d`; docs-only report commit follows). |

Implementation added:

- `genie/turn_context.py`: local strict/frozen/extra-forbidding P2 models for
  pure legacy browse/result/focus projections, exact v2 pending shapes
  (`BudgetQuestionV2`, `CheckoutFirstV2`, `CheckoutSecondV2`, `ReadOfferV2`,
  `QuantityQuestionV2`, `SwapQuestionV2`), inert nonfinancial
  `ClarificationQuestionV3` (7 kinds, question ID, partial fields/provenance,
  candidates/origin proof, TTL ≤300s, attempts 0..3, no approval token/raw
  utterance), `AdmittedSnapshot` and `ImmutableTurnContext` with safe
  `minimal_context()` projection. Invalid/unknown/expired/foreign/stale/
  disabled-memory state is dropped with stable `ContextIssue` values; input
  snapshots are deep-copied and never mutated.
- `genie/state_resolver.py`: pure `resolve_state(proposal, context,
  original_evidence) -> Resolution` with strict inert `Decision` variants
  (`AckDecision`, `ClarifyDecision`, `ReadPlanDecision`, `WouldMutateDecision`,
  `RejectDecision`) and `Resolution` state proposals (`proposed_question`,
  `pending_action`, `proposed_browse`, `browse_action`, `retire_result_set`,
  `clear_focus`). It verifies evidence grounding, classifies browse/refine/
  correction/ack/decline/read-offer/budget/card/line/quantity/clear-own acts,
  preserves v2 financial capabilities without authorizing them, never picks a
  first card/line on ambiguity, and emits inert hypothetical mutations or
  blocked legacy/clear-own markers only.
- `tests/turn_p2_fixtures.py`: shared synthetic snapshots/proposals/fixtures.
- `tests/test_turn_context.py`, `tests/test_state_resolver.py`: pure tests
  covering required P2 scenarios and static isolation.
- `tests/test_turn_interpreter.py`: extended the existing purity gate to include
  the two new pure P2 modules while still asserting no production module
  references any pure turn module.

## Test specification

| # | Guarantee | Test file / test | Type | Result | Evidence |
|---|---|---|---|---|---|
| 1 | Legacy browse/result/own-line/epoch state projects into frozen immutable context; input snapshot unchanged; minimal context is bounded/private and includes generic+price+rating+ETA+quantity | `tests/test_turn_context.py::test_build_turn_context_projects_legacy_state_immutably_and_minimal_context_is_private` | unit/static | PASS | focused pytest |
| 2 | All six existing v2 pending shapes round-trip exactly and tokens never enter minimal context | `tests/test_turn_context.py::test_v2_pending_shapes_are_preserved_exactly_and_never_leak_tokens_to_minimal`, `test_v2_read_offer_with_embedded_legacy_browse_task_preserves_exact_shape` | unit/security | PASS | focused pytest |
| 3 | Unknown/malformed/expired/foreign/stale-version pending and result state cannot gain authority | `test_malformed_unknown_foreign_or_expired_pending_is_dropped`, `test_malformed_expired_or_stale_result_set_cannot_gain_authority` | unit/security | PASS | focused pytest |
| 4 | Stale epoch/disabled memory drops derived browse/result/pending/focus context; malformed legacy fields fail closed | `test_personalization_epoch_and_disabled_memory_invalidate_derived_context`, `test_invalid_legacy_browse_and_epoch_values_are_dropped_fail_closed` | unit/security | PASS | focused pytest |
| 5 | v3 clarification projection enforces scope/generation/cart revision/expiry/TTL/attempts/extra-field/candidate proof rules; all seven nonfinancial kinds are strict and projectable | `test_v3_clarification_projects_only_current_scoped_question_and_safe_hint`, `test_v3_pending_scope_expiry_attempts_and_extra_fields_fail_closed`, `test_v3_pending_disabled_memory_and_candidate_proof_mismatch_are_rejected`, `test_all_seven_v3_nonfinancial_kinds_are_strict_and_projectable` | unit/security | PASS | focused pytest |
| 6 | Typed focus and bounded retired dish tombstones expire/validate fail-closed; snapshot authority and visible metadata are strictly bounded | `test_focus_and_retired_tombstones_are_typed_bounded_and_expiring`, `test_admitted_snapshot_authority_is_strict_and_visible_metadata_is_bounded` | unit/security | PASS | focused pytest |
| 7 | P2 modules import only pure stdlib/Pydantic/turn-types/context, never DB/MCP/web/LangGraph/network, and no production module references them | `test_pure_p2_modules_have_no_forbidden_imports_or_production_references`, `tests/test_turn_interpreter.py::test_no_network_or_production_imports_in_pure_modules` | static isolation | PASS | focused pytest |
| 8 | Read scope with subject/price/rating/ETA/quantity/venue/diet yields typed read plan; explicit generic read clears old topic/filters | `tests/test_state_resolver.py::test_browse_read_scope_with_generic_price_rating_eta_and_quantity_is_typed`, `test_explicit_generic_read_clears_old_topic_and_keeps_only_current_filters`, `test_rating_without_subject_defaults_to_dish_rating_like_existing_read_scope` | unit | PASS | focused pytest |
| 9 | Prior no-match unavailable topic survives filter-only refinement; explicit new topic (including unknown beverage) replaces it; correction patches explicit slots only | `test_prior_no_match_refinement_preserves_unavailable_topic_until_explicit_new_topic`, `test_correction_patches_only_explicit_slots_and_replaces_subject_explicitly` | unit | PASS | focused pytest |
| 10 | "Hmm, okay" acknowledges, preserves read task, retires old card authority; "Raise it to ₹200" is browse refinement vs explicit hard-cap inert `WouldMutate` and `browse_filter` read path | `test_hmm_okay_acknowledges_preserves_read_task_and_never_revives_card_authority`, `test_raise_it_to_200_is_browse_refinement_never_hard_cap_write`, `test_acknowledgement_while_sensitive_financial_pending_retires_only_that_question` | unit | PASS | focused pytest |
| 11 | "Yes" after v2 read offer yields read-only `ReadPlan` (no write/approval); expired/foreign/stale-revision offers cannot redeem | `test_yes_after_read_offer_is_read_only_and_expired_or_stale_offer_cannot_redeem` | unit/security | PASS | focused pytest |
| 12 | Same-account cross-tab, account/group switch, reset, stale generation/epoch/disabled memory never revive old authority; explicit new browse still works | `test_same_account_cross_tab_account_group_reset_and_stale_epoch_are_never_revived` | unit/security | PASS | focused pytest |
| 13 | Multiple cards/own lines/variants never pick a first target; focused v3 question proposed with scoped candidates; exact follow-up resolves chosen ordinal/variant; out-of-range/wrong answers increment attempts and close after 3 without extending expiry | `test_multiple_cards_never_blindly_pick_first_and_propose_v3_which_card`, `test_multiple_exact_variants_ask_focused_question_then_resolve_exact_variant`, `test_out_of_range_and_wrong_pending_answers_increment_attempts_and_expire_at_three`, `test_unique_own_line_resolves_exact_line_but_multiple_lines_clarify_and_never_guess` | unit/security | PASS | focused pytest |
| 14 | Fresh explicit code stays separate from stale card authority/retired tombstones; stale expired card returns refresh clarify | `test_fresh_explicit_code_is_separate_from_stale_card_authority_and_retired_list` | unit/security | PASS | focused pytest |
| 15 | Budget missing scope asks scope, then missing amount asks amount; typed follow-ups merge validated partials into inert `WouldMutate` budget change; wrong answers re-ask exact field and close after attempts; no persistence | `test_budget_missing_scope_then_amount_merges_partials_and_never_persists`, `test_wrong_budget_answer_keeps_partials_reasks_exact_field_and_closes_after_three` | unit/security | PASS | focused pytest |
| 16 | Clear-own asks inert nonfinancial confirmation and stays blocked/not enabled; v2 financial pending preserved and never authorized or leaked; explicit decline/negation closes exact pending, browse/result/focus without mutation or revival | `test_clear_own_only_proposes_nonfinancial_confirmation_and_stays_inert`, `test_v2_financial_pending_is_preserved_and_p2_never_authorizes_or_leaks_it`, `test_negation_and_decline_close_exact_pending_without_any_mutation_or_revival` | unit/security | PASS | focused pytest |
| 17 | Evidence/input failures reject with stable codes; pure plan has no execution surface and leaves persisted snapshot untouched with network blocked | `test_evidence_and_input_failures_are_stable_rejects_and_never_mutate`, `test_pure_plan_has_no_execution_surface_and_persisted_snapshot_stays_untouched` | unit/static | PASS | focused pytest |

## Coverage and known gaps

- The pinned dev environment (`requirements-dev.txt`) has no `pytest-cov` /
  `coverage` module, so no numeric coverage percentage was measured or claimed.
  The focused tests exercise every new P2 decision/transition branch, all v2
  pending shapes, all seven v3 question kinds, projection failure issue classes
  and static import isolation.
- No persistence, DB/MCP/FastAPI/LangGraph/network/provider import or call was
  added; no production route, `agent.py`, `pending.py`, `browse.py`,
  `chat_replay.py`, commerce/policy/checkout/auth code, frontend, migration,
  Render/Neon configuration or deployed service was changed.
- Independent semantic (S) context/clarification review and integrity/safety
  (I) scope/capability-lifetime review on this exact P2 tree remain pending;
  PR #33 remains pinned to P0/P1 commit `52040e5` and untouched.
- Physical microphone/speech, live provider billing/quality, two-device group
  testing and hidden downstream P3+ behavior remain unverified and out of scope.

## Merge evidence

- Branch: `feat/turn-state-p2`, stacked on P0/P1 commit `52040e5` (base `main`
  `eec9fc50a18e84fe424b0ce9c65c302069fb7070`).
- RED checkpoint: `7f9c4f7` (`test: add P2 state projection and referent
  resolver reproducers`), captured before implementation with collection
  failures for the missing modules.
- GREEN checkpoint: `e99f544` (`feat: add pure P2 turn context and state
  resolver`).
- Follow-up pure test checkpoint: `1ac1e2d` (`test: cover P2 decline cleanup
  without mutation`).
- **Not merged, not deployed, not activated, default OFF/no integration.**
  P3–P7 remain unstarted and require separate explicit approval.

## P2 correction freeze (independent review findings)

- Exact prior #34 canonical tree: `5e8ae725abc1d18fcbc37335179ce43fd0a8ccb0`.
- Fixed obsolete derived ranking floor on clear/mode change, empty persisted
  money bounds, far-future v2 expiry, token-bound exact own-line aliases,
  and complete variant/venue identity for pending line candidates.
- Ordinary same-chat inheritance survives personalization opt-out; actual
  epoch-bound personalization/history is stripped or rejected.
- Admitted contexts now carry a full canonical consistency digest and
  revalidate immutable actor/cart/scope/request/revision/epoch bindings.
  A digest inside this trusted server boundary is not authentication or
  permission to call commerce; authoritative admission remains upstream.
- Generated v3 questions retain a bounded typed turn lineage, distinct
  request keys/digests, exact normalized field provenance, and integrity
  digest. An unsealed imported question cannot authorize a hypothetical
  mutation. Pending answers for budget use an anchored whole-command or
  exact missing-field grammar; model-supplied scope/amount cannot invent
  authority. Original raw utterances are not persisted in questions.
- Every valid resolution binds the canonical proposal, admitted origin and
  context digest, and utterance hash. The optional ephemeral utterance is
  excluded from serialized output; downstream telemetry must not serialize
  whole proposals or private evidence.
- Focused P0–P2 regression run: **296 passed**. Before the final small
  scope/version hardening, prior reproduced S probes 41/41 passed, I
  successor probes 9/9 passed, original I 27/28 (P15 lacked current
  visible-card proof; safe rejection is expected, and S01 with fresh
  visible proof passed). Ruff passed. Exact candidate requires independent
  S/I re-review; no activation, merge, deployment or live provider use.

### Follow-up independent S/I corrections
The successor also checks literal ordinal, alias, code and name role evidence
against the original utterance. Contradictory/multiple selectors and model
translations to a different card or owned line clarify safely. The provider
minimal-context projection now revalidates the exact admitted context before
serialization and fails without exposing stale personalized labels.
Focused P0–P2 regressions: **306 passed**; previous S supplemental 23 cases
passed, I targeted 11 cases passed (including copied minimal projection
privacy); Ruff passed. Exact successor awaits independent re-review.
