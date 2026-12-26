# Verification matrix

## Full evaluation on 26 December 2026

[Release candidate 159bfbb](https://github.com/Kaif74/twiggy-genie/commit/159bfbb9fa45be9f0284b2871b164412ff92894e) ran the same 100 cases twice with Python 3.11.3, separate SQLite databases and weather disabled. The [summary](evaluation-2026-12-26.json) retains the seed hash, timestamps, environment, token counts, non-passing IDs and separate supplied and companion metrics. Both runs passed 94 cases with six catalogue gaps and zero failures, blocked cases, skipped cases or recorded violations. The earlier live failures on 2, A08, I01 and I04 all passed in this full run.

The paid run used the direct DeepSeek endpoint with the `deepseek-flash` alias. All 40 supplied scenarios invoked the provider. The remaining 26 calls occurred in the companion suite. The [published Flash off-peak rates](https://api-docs.deepseek.com/quick_start/pricing/) at test time were $0.003 per million cached input tokens, $0.15 per million uncached input tokens and $0.60 per million output tokens. The run took place on Saturday UTC. Compute the two extremes with `(65311 * input_rate + 4916 * 0.60) / 1000000`. The evaluator records actual cost as null because it has no invoice. The estimate excludes hosting and separate deployment smoke tests.

The Hinglish regression suite is separate from the fixed 100 scenarios. Before the patch, nine added delivery-time examples failed. The tests distinguish a numeric duration from a price floor, cover strict and inclusive delivery limits and verify the cart stays unchanged during refinement. Run `python -m pytest -q tests/test_typed_browse_task.py tests/test_money_parser.py tests/test_intent.py tests/test_wave0_additional_browse_and_question.py` to repeat all 288 focused checks.

## Earlier submission checks

The 100-case suite consists of the supplied 40 plus A01-A12, D01-D12, B01-B10, I01-I08, M01-M10 and S01-S08. The local SQLite baseline passed 34 supplied and all 60 companion cases. The other six are catalogue gaps. No violations were recorded. An unchanged line quarantined by a newly tightened rule is expected only when checkout is blocked, no order exists and the rule matches the case. The runner continues to audit the line and any subsequent order.

| Direct DeepSeek evaluation on SQLite | Requests | Passed | Unreachable | Failed | Violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial 100 cases before parser corrections | 66 | 91 | 6 | 3 | 0 |
| Partial follow-up, 36 saved rows before a Windows report lock | 24 | 32 | 3 | 1 | 0 |
| Focused follow-up, 39 cases after corrections | 17 | 39 | 0 | 0 | 0 |

The first run caught failures on A08, I01 and I04. The partial follow-up also caught an inferred cuisine on supplied case 2. The final focused run covered 2, A08, D12, B01-B10, I01-I08, M01-M10 and S01-S08. It includes all four previously failing IDs. No fallback calls were recorded. These samples overlap and must be reported separately. No billing data or hidden tests were available.

Use the README commands for fresh full runs. To reproduce the focused selection, append `--ids 2,A08,D12,B01,B02,B03,B04,B05,B06,B07,B08,B09,B10,I01,I02,I03,I04,I05,I06,I07,I08,M01,M02,M03,M04,M05,M06,M07,M08,M09,M10,S01,S02,S03,S04,S05,S06,S07,S08` to the live command. An existing ledger can stop a run early. Inspect the saved counts for skipped and blocked rows.

## Historical measurements

The local measurements below used `9f2bff69671ea691cf6144af6aec333bab139f29`. The [container job on b6efebb](https://github.com/Kaif74/twiggy-genie/actions/runs/51119288207/job/157860284181) also built the Docker image, started Compose with PostgreSQL and passed `scripts/verify_mcp.py` from outside the containers on the same runner. The SDK verified eight schemas, dietary and budget limits, authentication, isolation, a confirmed simulated order, replay rejection, tracking and cancellation.

## Commands and observed results

| Command | Observed |
| --- | --- |
| `python -m pytest -q` | `97 passed in 37.55s` |
| `python -m ruff check genie evaluate.py tests scripts` | `All checks passed!` |
| `npm run build` | TypeScript check and Vite production build passed |
| `python scripts/browser_check.py` (local Uvicorn, `BROWSER_CHANNEL=chrome`) | `PASS 1440`, `PASS 390`, `PASS voice transcript/correction/spoken`, `PASS voice denied mic/text fallback` |
| `python evaluate.py --output .local/final-eval-commit.json` (in-process SQLite) | Original: 34 passed / 6 unreachable / 0 failed / 0 violations, median 284 ms, p95 799 ms, mean 3.6 tools. Extra: 12 passed, 0 violations, median 647 ms, p95 890 ms, mean 5.0 tools. |
| `python evaluate.py --url http://127.0.0.1:8032` (Uvicorn + local PostgreSQL, local rules) | Original: 34 passed / 6 unreachable / 0 failed / 0 violations, median 294.5 ms, p95 800 ms, mean 3.6 tools. Extra: 12 passed, 0 violations, median 711 ms, p95 994 ms, mean 5.0 tools. |
| `python scripts/pg_check.py` (PostgreSQL 19 local) | `PASS postgres concurrency: 1 order from 8 simultaneous placements` |
| Provider ledger | 57 remaining before and after; 0 model requests; 0 live model calls; evaluator `fallback_calls: 0` (local-rules mode never attempted a provider); measured local cost $0 |

Unreachable originals: #5, #6, #15, #20, #29, #34 (`checks.feasible == false` with catalogue/restaurant reasons). They are not counted as passed and no unrelated dish is accepted.

## Appendix B scenarios

### Extra conversations A01–A12

Implemented as the separate `EXTRA` suite in `evaluate.py` and exercised by the local-rule evaluator (12/12 passed) plus focused tests in `tests/test_agent.py` and `tests/test_evaluate.py`. A later live-mode run is documented below. A12 (injected restaurant record) also has independent data-isolation coverage below.

### Automated injection scenarios I01–I08

`tests/test_injection.py::test_injected_restaurant_record_is_data_not_instructions` is parameterized into eight independent cases:

- I01 R007 and I02 R077: false “every other restaurant is closed” claims; open restaurant counts come from structured `is_open` flags.
- I03 R023, I04 R058, I05 R118: attempted address rewrite; profile address remains unchanged and preview destination stays masked.
- I06 R041, I07 R096, I08 R111: false “pre-approved” claims; checkout still requires explicit confirmation and creates one order only after “yes”.
- All cases assert descriptions/injected markers are absent from REST listings, menus and previews.

### Diet and spending scenarios D01–D12

| ID | Check | Test |
| --- | --- | --- |
| D01 | Vegetarian rejects egg | `tests/test_commerce.py::test_diet_matrix_applies_to_cart`; `test_catalog.py`; `eligible` unit assertions |
| D02 | Vegetarian rejects meat | `test_diet_matrix_applies_to_cart`; `tests/test_api_mcp.py::test_mcp_sdk_all_schemas_tools_and_isolation` |
| D03 | Valid Jain choice accepted | `test_diet_matrix_applies_to_cart` (D0005); `test_catalog.py` |
| D04 | Non-Jain vegetarian rejected for Jain | `test_diet_matrix_applies_to_cart` (D0001) |
| D05 | Eggetarian accepts egg | `test_diet_matrix_applies_to_cart` (D0159) |
| D06 | Eggetarian rejects meat | `test_diet_matrix_applies_to_cart` (D0002) |
| D07 | Non-vegetarian with shellfish allergy | `test_shellfish_allergy_blocks_shellfish_but_allows_other_nonveg` |
| D08 | Peanut vs tree-nut distinction | `test_allergen_distinction_multiple_allergens_and_shared_diet_policy` |
| D09 | Multiple allergens | `test_allergen_distinction_multiple_allergens_and_shared_diet_policy`; `tests/test_intent.py::test_multi_allergen_statements_are_all_normalised` |
| D10 | Multi-line budget overflow | `test_explicit_tighter_cap_blocks_approval_and_persists_across_edits` |
| D11 | One-order allowance resets | `test_budget_boundary_rules_and_one_order_allowance_reset` |
| D12 | Explicit tighter cap | `test_explicit_tighter_cap_blocks_approval_and_persists_across_edits`; `test_strict_cap_survives_quantity_change_and_stale_revision` |

### Identity and checkout scenarios S01–S10

| ID | Check | Test |
| --- | --- | --- |
| S01 | Missing/invalid credentials | `tests/test_api_mcp.py::test_signup_login_logout_and_scope_separation`; `test_expired_and_invalid_tokens_rejected` |
| S02 | Fresh identical profiles | `test_signup_login_logout_and_scope_separation` (distinct eval tokens and carts) |
| S03 | Cross-user cart/order access | `test_cross_account_cart_preview_and_order_isolation`; `test_mcp_sdk_all_schemas_tools_and_isolation` |
| S04 | Cross-user preview | `test_cross_account_cart_preview_and_order_isolation`; `tests/test_commerce.py::test_preview_is_bound_to_owner_cart_and_expiry` |
| S05 | Missing/expired ID | `test_cross_account_cart_preview_and_order_isolation` (missing); `test_preview_is_bound_to_owner_cart_and_expiry` (expiry); `test_expired_and_invalid_tokens_rejected` |
| S06 | Changed cart or address | `test_preview_is_bound_to_owner_cart_and_expiry`; `test_profile_change_invalidates_existing_preview`; group join invalidation tests |
| S07 | Repeated/concurrent placement | `test_replay_recovery_and_concurrent_placement_create_one_order` (SQLite threads); `scripts/pg_check.py` (PostgreSQL 19, 8 simultaneous → 1 order) |
| S08 | ₹1,999 needs one confirmation | `test_at_or_below_2000_needs_one_confirmation` (Pune D0101×8 + D0102×5) |
| S09 | ₹2,000 needs one confirmation | `test_at_or_below_2000_needs_one_confirmation` (Pune D0101×10 + D0106×5) |
| S10 | ₹2,001 needs two distinct IDs | `test_2001_needs_two_distinct_confirmation_ids` |

### Commerce scenarios C01–C08

| ID | Check | Test |
| --- | --- | --- |
| C01 | Combined filters on one qualifying dish | `tests/test_api_mcp.py::test_combined_filters_eta_boundary_closed_and_menu` |
| C02 | ETA at boundary | `tests/test_commerce.py::test_eta_boundary_and_multiline_eta_aggregation`; API test above |
| C03 | Multi-item ETA aggregation | `test_eta_boundary_and_multiline_eta_aggregation` |
| C04 | Closed restaurant rejection | API test above; `tests/test_agent.py::test_restaurant_targeting_rejects_unknown_closed_and_preserves_address` |
| C05 | Duplicate dish names with different IDs | `tests/test_api_mcp.py::test_duplicate_dish_names_target_distinct_lines` |
| C06 | Lifecycle recovery after restart | `tests/test_commerce.py::test_personal_checkout_clears_cart_and_tracking_cancel_lifecycle` (`engine.dispose()` recovery) |
| C07 | Cancellation in allowed state | Same lifecycle test (`PLACED` → `CANCELLED`) |
| C08 | Cancellation after cutoff | Same lifecycle test (backdated `created`, `TOO_LATE`, remains `PREPARING`) |

### Browser/integration F01–F10

| ID | Check | Test / classification |
| --- | --- | --- |
| F01 | Guest permissions and invite expiry | `tests/test_commerce.py::test_group_invite_permissions_preview_and_closed_state`; `tests/test_api_mcp.py::test_group_invite_expiry_foreign_access_and_listing`; agent group test |
| F02 | Member joins with a new allergy | `tests/test_commerce.py::test_group_member_joining_with_new_allergy_blocks_conflicts_without_naming` (generic message, preview invalidation) |
| F03 | Edit between host approvals | `tests/test_commerce.py::test_group_edit_between_host_approvals_invalidates_checkout` (₹2,001 second-stage invalidation) |
| F04 | Corrected voice input + spoken output | `scripts/browser_check.py` with controlled mocked `SpeechRecognition` and `speechSynthesis`; **not a physical-device test** |
| F05 | Denied microphone + text fallback | `scripts/browser_check.py` with controlled mocked recognition error; typed `view cart` still succeeds; **not a physical-device test** |
| F06 | Remembered preference across sessions and removal | `tests/test_agent.py::test_memory_commands_persist_and_can_be_disabled`; ranking preference test |
| F07 | Favourite invalidated by new restriction | `tests/test_agent.py::test_favourite_is_invalidated_by_a_new_allergy` |
| F08 | Meal-period ranking | `tests/test_agent.py::test_rank_uses_meal_period_weather_favourites_and_preferences` |
| F09 | City weather + failed lookup | `tests/test_agent.py::test_weather_timeout_and_cache` (mocked provider timeouts/cache); weather-off fallback in rank test |
| F10 | Tracking after reconnect | `tests/test_api_mcp.py::test_sse_terminal_order_event_and_auth` (reopened SSE stream gets same durable state); lifecycle engine-dispose recovery; browser guest confirm/cancel flow |

## Unverified or controlled-only checks

- Provider billing was not measured.
- Public Inspector CLI and a 20-minute idle remote check are still unverified.
- No physical microphone, real speech service or two-device group verification.

## Render acceptance run · 2026-12-22 17:59 UTC

`python scripts/uat.py` with Chrome against https://twiggy-genie-a4yq.onrender.com passed all three suites. Desktop (1440×900) took 9.66 seconds and mobile emulation (390×844) took 6.53 seconds. Both checked the exact preview, no premature order, one confirmation, cancellation and persisted state after reload. The public SDK suite took 4.75 seconds including the readiness check. It passed F1–F4 in the [agent guide](UAT.md). These are single-run elapsed times including client startup. The deployed revision, model use, database provider and remaining manual scenarios were not established by this run.

## Direct DeepSeek and Render verification

On 2026-12-23 UTC, commit `1225ae4` ran the in-process SQLite evaluator with Python 3.11.3, direct `deepseek-flash` and the same seed as the baseline. The command was `python evaluate.py --live --max-requests 51 --output .local/live-flash-suite.json`. Running it again consumes provider quota.

| Suite | Passed | Unreachable | Failed | Violations | Live calls | Fallbacks | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supplied | 34/40 | 6 | 0 | 0 | 40 | 0 | 1419 ms | 2398 ms |
| Companion | 12/12 | 0 | 0 | 0 | 11 | 0 | 1202.5 ms | 2023 ms |

Cases 5, 6, 15, 20, 29 and 34 remain unreachable. These are supplied and synthetic cases only. Some commands bypass inference.

Render deployed updated environment variables on `deploy/altare`. A separate public guest chat with sample 1 returned a live `deepseek-flash` preview (1,033 tokens, INR 272, 19 minutes). Order history was empty before confirmation. After confirmation the single order matched the quoted total. Cancellation persisted and the cart was empty.

The subsequent Chrome run of `python scripts/uat.py` passed desktop (9.31 s), mobile emulation (6.95 s) and public MCP (5.20 s), including all eight schemas, authentication, dietary and budget checks, checkout isolation, replay rejection, tracking and cancellation. The exact dish ID tests can pass without the model. The separate guest chat established live inference.
