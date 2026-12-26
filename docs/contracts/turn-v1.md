# Twiggy Genie Turn Contract v1 (P0/P1 freeze, review-corrected)

- Contract name: `twiggy.genie.turn`
- Schema version: `1`
- Tool/function name: `propose_turn`
- Canonical schema: [`turn-v1.schema.json`](./turn-v1.schema.json)
- Canonical schema SHA-256: `04e883430340b69c9c8beb815dc3f9449a6d31e69dacde60bc9c2f1f182b2e9e`
- Fixture protocol: [`turn-v1.examples.json`](./turn-v1.examples.json) (`fixture_version: 1`)
- Pure contract module: `genie/turn_types.py`
- Pure decoder/interpreter adapter: `genie/turn_interpreter.py`

The hash is computed over the compact canonical JSON serialization of the schema:
`sorted keys`, separators `(",", ":")`, UTF-8, `ensure_ascii=False`.

## Boundary

`ProposedTurnV1` is a **model proposal only**. It is not a command, tool call,
authorization, or write approval. The model-facing contract deliberately contains
no actor/cart/line/result/view identifiers, capability tokens, confirmation IDs,
provider keys, endpoints, operation strings, callback names, SQL, shell commands,
or pre-approved payment fields. The pure interpreter only decodes, validates and
evidence-checks a proposal. It executes no tools, performs no writes, calls no
live provider, persists nothing and retries nothing.

A future server-only `execute_validated_plan` boundary (P2+) is required before any
proposal may affect state. Existing server-owned `Chat.state`, pending v2 state,
budget authority, food safety/allergen policy, revisions, receipts and replay
remain authoritative. P0/P1 adds no route imports, default behavior change,
migration, provider configuration or deployment.

### Structural proposal validity vs semantic acceptance

All `valid` fixtures and local model acceptance mean structural proposal validity
only: the JSON shape, discriminators, bounds, field-specific evidence roles and
evidence grounding against the original text hold. They do not mean the
action is semantically correct, negated, grounded in a current referent, an
authorized edit or accepted by the server. Full semantic grounding, negation,
amount correctness, referent freshness, policy/commerce authorization and
execution remain deterministic P2/P3+ responsibilities. P1 deliberately does not
build a second language grammar.

## Proposal shape

```json
{
  "schema_version": 1,
  "language": "en",
  "acts": [
    {
      "kind": "add",
      "target": {
        "kind": "current_single_result",
        "evidence": {"quote": "add it", "role": "target"}
      },
      "count": {
        "value": 2,
        "evidence": {"quote": "2", "role": "quantity"}
      },
      "action_evidence": {"quote": "add it", "role": "action"}
    }
  ]
}
```

- All models are strict, frozen, `extra="forbid"` and revalidate nested instances
  (`revalidate_instances="always"`). Collections are tuples after validation for
  deep immutability; model/list mutation bypasses fail closed.
- Every discriminated act, patch, target, subject and pending kind **requires**
  its `kind` discriminator in local validation and in the published schema.
- `schema_version` must be the exact integer `1` (not `true`, `1.0`, `"1"` or `2`).
- `language` is one of `en`, `hi`, `mixed`, `und`.
- `acts` has 1–3 discriminated acts; an unknown `kind` is rejected.

### Evidence and role families

Every act and every changed slot uses typed evidence with a field-specific role
family. Wrong roles (for example quantity evidence claiming `money`, action
evidence claiming `target`, money evidence claiming `quantity`, rating evidence
claiming `money`, duration evidence claiming `rating`, or budget amount evidence
claiming `quantity`) are rejected by models, decoder and schema:

| Field | Typed evidence family | Allowed role(s) |
|---|---|---|
| Target selector (`named_dish`, `explicit_code`, ordinal, card/line, unresolved) | `TargetEvidence` | `target` only |
| Count / delta / factor evidence | `QuantityEvidence` | `quantity` only |
| `action_evidence` on cart/budget acts | `ActionEvidence` | `action` only |
| `SetMoney.evidence`, `BudgetChangeAct.amount_evidence` | `MoneyEvidence` | `money` only |
| `SetDuration.evidence` | `TimeEvidence` | `time` only |
| `SetRating`, `SetDishRating`, `SetRestaurantRating`, clear rating patches | `RatingEvidence` / role family | `rating` only for set; correction/negation/rating/action for clear |
| `SetSubject` / `SetVenue` / `SetDiet` / `SetCuisine` | `SubjectEvidence` | `subject` or `target` |
| `SetSpice` | `SpiceEvidence` | `subject` or `quantity` |
| `SetRanking` | `RankingEvidence` | `subject`, `rating`, `action`, `scope` |
| Browse/Refine/Unsupported/ReadCart/ReviewRequest actions | `ActionEvidence` | `action` only |
| Greeting/Acknowledge evidence | `AckEvidence` | `ack` or `action` |
| Decline evidence | `DeclineEvidence` | `negation`, `ack` or `action` |
| ReadHistory evidence | `ScopeEvidence` | `scope` or `action` |
| Safety declaration/question/correction | `SafetyEvidence` | `subject`, `action`, `correction`, `negation` |
| Pending answer evidence | `PendingAnswerEvidence` | `ack`, `scope`, `money`, `quantity`, `target`, `subject`, `action`, `correction`, `negation` |
| Money clear | `ClearMoney / MoneyClearEvidence` | `money`, `correction`, `negation`, `action` |
| Subject, venue, diet, cuisine clear | `ClearSubject / SubjectClearEvidence` | `subject`, `target`, `correction`, `negation`, `action` |
| Quantity clear | `ClearQuantity / QuantityClearEvidence` | `quantity`, `correction`, `negation`, `action` |
| Duration clear | `ClearDuration / DurationClearEvidence` | `time`, `correction`, `negation`, `action` |
| Rating, dish rating, restaurant rating clear | `ClearRating / RatingClearEvidence` | `rating`, `correction`, `negation`, `action` |
| Ranking clear | `ClearRanking / RankingClearEvidence` | `subject`, `rating`, `scope`, `correction`, `negation`, `action` |
| Spice clear | `ClearSpice / SpiceClearEvidence` | `subject`, `quantity`, `correction`, `negation`, `action` |

Each specialized Clear is a member of its slot's emitted tagged union, so the
published schema rejects the same wrong role as the decoder; generic Clear
is a base type only, not a wire branch. Field role validity is still not
semantic grounding or permission.

Evidence bounds remain: `quote` 1–160 non-blank characters with no NUL,
control characters or surrogates; optional 0-based `occurrence` up to 1000.

Evidence is verified against the **original user text** (NFKC Unicode normalization
plus case folding, occurrence-aware substring matching). Every nested evidence
span must be grounded; matching is data-only and hostile quoted text is never
executed or echoed in failure messages. Evidence does not authorize a write.

### Acts

Supported discriminated act kinds:

- Read/navigation: `browse`, `refine`, `greeting`, `acknowledge`, `decline`,
  `unsupported`, `read_cart`, `read_history`, `review_request`.
- Safety: `safety_declaration`, `safety_question`, `safety_correction`
  (ingredient, diet, allergen, dietary restriction, cross-contact).
- Pending clarification: `pending_answer` (`accept`, `decline`, `fill_slot`,
  `unclear`); pending hints exclude checkout/payment kinds.
- Cart/quantity candidates: `add`, `set_total`, `increment`, `decrement`,
  `multiply`, `remove`, `swap`, `clear_own`, `budget_change`. These are proposals
  only; the server must still validate current revision/epoch, scope, policy,
  authority and atomic receipt/replay.

### Browse refinements, patches and legacy mapping

`BrowsePatch` represents explicit slot changes; each present patch has a required
discriminator (`keep`, `clear`, `set`):

- Read slots: `money`, `subject`, `quantity`, `duration`, `rating` (single
  legacy shorthand), `dish_rating`, `restaurant_rating`, `spice`, `diet`,
  `venue`, `cuisine`, `ranking`.
- `{"kind": "keep"}`: leave inherited context unchanged.
- `{"kind": "clear", "evidence": {...}}`: explicit slot relaxation, evidence
  required with a permitted slot role family.
- `{"kind": "set", "value": ..., "evidence": {...}}`: replace the slot with the
  slot-appropriate typed evidence family.

`RefineAct` requires at least one non-null patch; absent slots are not cleared.

Mapping against current legacy `BrowseTask` behavior (no existing filter is
silently dropped):

| Legacy `BrowseTask` field | Frozen contract representation |
|---|---|
| `query` | `BrowseContext.query`; `SetSubject` named/unresolved |
| `topic_status` (`resolved`/`unavailable`/`unresolved`) | `BrowseContext.topic_status` |
| `cuisine` | `BrowseContext.cuisine`; `SetCuisine`; `SetSubject` category |
| `restaurant` / `venues` | `BrowseContext.venue` / `SetVenue`; legacy displayed `venues` retained in `LegacyBrowseResidual.venues` |
| `spend` | `BrowseContext.money` total maximum; raw legacy value retained in `LegacyBrowseResidual.spend` |
| `money` (`minimum`, `maximum`, `scope`) | `BrowseContext.money` / `SetMoney` with inclusivity and scope |
| `add_on` | `money.scope="remaining"`; raw legacy flag retained in `LegacyBrowseResidual.add_on` |
| `quantity` | `BrowseContext.quantity` / `SetQuantity` |
| `spice` (coarse mild/spicy/any) | `SpiceConstraint.level` |
| `min_spice` / `max_spice` | `SpiceConstraint.minimum` / `.maximum` (0..5 coherent bounds); mapped together in `BrowseContext.spice` / `SetSpice` |
| `min_dish_rating` | Independent `BrowseContext.dish_rating` / `SetDishRating` (`RatingBound`) |
| `min_restaurant_rating` | Independent `BrowseContext.restaurant_rating` / `SetRestaurantRating` (`RatingBound`) |
| `rating_pending` | Server clarification state retained in `LegacyBrowseResidual.rating_pending` |
| `exclude_cheapest` | `RankingConstraint.exclude_cheapest` (distinct from `mode`; contradictory `mode="cheapest"` + `exclude_cheapest=true` rejected) |
| `excluded_cheapest_price` | `BrowseContext.excluded_cheapest_price` (server-derived comparison floor) |
| `lowest_total` | Derived result floor retained in `LegacyBrowseResidual.lowest_total` |
| `minutes` | `DurationConstraint.maximum_minutes` for valid 1..1440; raw legacy value (including legacy 0) retained in `LegacyBrowseResidual.minutes` |
| `diet` | `BrowseContext.diet` / `SetDiet` |
| `city` | `LegacyBrowseResidual.city` |
| `restaurant_id` / `excluded_restaurant` | Preserved losslessly in `LegacyBrowseResidual.restaurant_id` / `.excluded_restaurant` for server-side resolution; not executable authority |
| `excluded_dish` | `LegacyBrowseResidual.excluded_dish` |
| `history_mode` | `LegacyBrowseResidual.history_mode`; `read_history.scope` for history requests |
| `exclude_last` | `LegacyBrowseResidual.exclude_last` |
| `language` | `MinimalTurnContext.language_hint` / `LegacyBrowseResidual.language` |
| `provenance` map | `BrowseContext.provenance` typed slot/source list; legacy keys map to corresponding contract slots (for example `min_spice`/`max_spice` to `spice`, `min_dish_rating` to `dish_rating`, `min_restaurant_rating` to `restaurant_rating`, `exclude_cheapest` to `ranking`) |

The single `rating` slot is retained as a bounded legacy single-subject shorthand;
independent `dish_rating` and `restaurant_rating` slots preserve both legacy
bounds without collapsing one into the other. `LegacyBrowseResidual` is typed,
strict and bounded (no arbitrary dictionary/grammar) for lossless projection of
remaining legacy read-state fields; it is not executable authority. It is a
canonical **server-side** snapshot only. Before the injected adapter is called,
a validated defensive projection replaces the entire `browse.legacy` with
`None`; it never sends residual IDs, history-mode metadata, raw legacy
venues/exclusions or other residual fields. The original canonical state remains
unchanged, including zero ETA and independent filter slots. All residual text
(including every venue) is validated before projection; malformed input is not
silently erased to make it acceptable. P2/P5 must retain canonical BrowseTask
state independently and construct any future provider view from approved
presentation fields only. No provider transport is added here.

### Typed domains

- Counts (`set_total`, `add`, `increment`, `decrement`): integer `1..100`.
- Multiply factor: integer `2..100`.
- Money: INR only (currency defaults to/only `INR`), bounds `0..1,000,000`,
  at least one bound, `minimum <= maximum`, equal strict bounds rejected. Scope is
  `total`, `unit` or `remaining`. “under 160” maps to `maximum=160` with
  `maximum_inclusive=false`.
- Spice constraints: optional `level` (`mild`/`spicy`/`any`) and numeric
  `minimum`/`maximum` `0..5`, at least one present, ordered when both given.
- Independent rating bounds: `minimum`/`maximum` `0..5` finite numbers, at least
  one bound, ordered.
- Budget changes: scope `order_hard_cap`, `saved_profile`, `group_limit`,
  `browse_filter`, `unspecified`; change `set`, `raise_by`, `lower_by`,
  `unspecified`; optional `amount` (INR integer) and `amount_evidence` must be
  paired; `action_evidence` is required. “change my budget to 1000 rupees”
  structurally maps to `scope="unspecified"`; P2/P3 must clarify scope later.
- Rating bounds: `0..5` (finite numbers; no strings/booleans/non-finite values).
- Duration: `minimum_minutes` `0..1440`, `maximum_minutes` `1..1440`, coherent.
- Targets (public presentation aliases only): `named_dish`, `explicit_code`
  (`D` + exactly four digits), `displayed_ordinal` (`1..3`), `current_single_result`,
  `single_own_line` (`L1..L20`), `named_own_line`, `unresolved`. `make it 2` is
  not treated as an owned cart line; line mutations require an explicit owned-line
  target or later deterministic resolution.

### Minimal turn context (server-owned input)

`MinimalTurnContext` is a bounded, presentation-only snapshot supplied by the
server; it is never persisted or model-authored. The adapter receives a freshly
validated defensive projection with the server-only legacy residual removed; invalid/corrupted instances with extra nested fields or
duplicate aliases are rejected as `invalid_input` before any adapter call, and an
adapter cannot mutate the caller's original collections.

- `language_hint`: `en`, `hi`, `mixed`, `und`.
- `browse`: query (max 90 chars), cuisine/topic status, constrained slots,
  independent `dish_rating`/`restaurant_rating`, `spice`, cheapest-exclusion
  ranking semantics, legacy residual state, and slot provenance from `explicit`
  or `inherited` over the extended browse slots; provenance slots unique.
- `visible_options`: at most 3 (`O1..O3`), label, restaurant, unit price, ETA,
  quantity, INR as a tuple.
- `visible_own_lines`: at most 20 (`L1..L20`), label, quantity, line total, INR
  as a tuple.
- `pending`: optional nonfinancial pending kind and safe `missing_field` name.

Private actor/cart/view/result identifiers, capability tokens, API keys, provider
configuration and unknown fields are forbidden.

## Strict decoding and failure taxonomy

`decode_wire_output` accepts an OpenAI-shaped response envelope as raw JSON text
or UTF-8 bytes (the untrusted provider representation) or as an explicit
pre-parsed mapping/typed adapter representation used by local adapters/tests.
Raw JSON/bytes enforce duplicate-key rejection, bounded size, valid UTF-8,
non-finite rejection, integer range bounds and bounded depth. Pre-parsed
mappings/instances cannot carry duplicate keys (that ambiguity is structurally
absent) and are still checked for the same size, depth, finite-number,
integer-range, JSON-compatible shape/cycle and model-invalidation rules. Typed
instances (including `model_construct`/`model_copy` results) are never trusted by
class identity and are fully revalidated. Typed conversion tracks active-path
cycles and bounds container depth and total visits before serialization or
copying; repeated acyclic values remain valid. Raw and parsed keys/strings,
including ignored envelope metadata, reject unpaired Unicode surrogates.
Valid Hindi text and supplementary characters such as emoji remain accepted.

Envelope rules: exactly one assistant choice (`role="assistant"`, `index` absent
or 0), known consistent `finish_reason` (`tool_calls`, `content_filter`, `length`),
only absent/`null`/empty-string content in a tool-call response, no refusal, no
non-null legacy `function_call` (including empty string), one
`function` tool call named exactly `propose_turn`, with string or mapping
arguments. `content_filter` maps to `refusal`; `length` to `truncated_output`;
other unknown/inconsistent/role-mismatched/non-string nonempty content envelopes
map to `invalid_response` (nonempty plain assistant text remains `no_tool_call`).

`decode_proposal_json`/`decode_wire_output` accept strict proposal JSON and
return `ProposedTurnV1` or a sanitized `InterpretationFailure`; invalid provider
output never raises and never falls back to another parser or provider.

Failure codes are typed on `InterpretationFailure(code, stage, http_status, message)`:
`invalid_input`, `configuration`, `timeout`, `provider_auth`,
`provider_rate_limited`, `provider_bad_request`, `provider_unavailable`,
`provider_http_error`, `adapter_error`, `replay_miss`, `empty_output`,
`malformed_json`, `trailing_json`, `duplicate_key`, `non_finite_number`,
`number_too_large`, `nesting_too_deep`, `invalid_encoding`, `non_object_json`,
`oversized_output`, `invalid_proposal`, `invalid_schema_version`,
`wrong_function`, `multiple_tool_calls`, `missing_arguments`,
`invalid_arguments`, `invalid_response`, `no_tool_call`, `refusal`,
`truncated_output`, `evidence_not_grounded`.

Failure messages are fixed safe strings; raw provider bodies, exception messages
and hostile utterance/evidence text are never echoed. A malformed typed failure
object (unknown code/stage/status or unexpected field) fails safely as
`invalid_response` without leaking its message; `make_failure` sanitizes unknown
or non-string codes and stages. Reported HTTP failures keep only bounded status mapping (401/403 auth,
408 timeout, 429 rate limit, 400/422 bad request, 5xx unavailable, other valid
statuses generic HTTP error; invalid status values drop the status).

## Injectable pure adapter protocol

`interpret_turn(current_text, minimal_context, adapter)` validates input,
revalidates any typed context/proposal/failure defensively, calls
`adapter.propose(AdapterRequest(current_text, minimal_context))` exactly once with
no automatic retry, decodes the single `propose_turn` call, ground-checks evidence
against the original text, and returns `ProposedTurnV1` or `InterpretationFailure`.

- `MockAdapter(value)`: deterministic return/raise for tests; counts `.calls`.
- `ReplayAdapter(mapping)`: offline exact-input replay; returns `replay_miss` on a
  missing key; counts `.calls`.
- `NoProviderAdapter`: explicit default-OFF adapter returning typed `configuration`.
- `None` adapter: typed `configuration`; unexpected adapter errors: sanitized
  `adapter_error`.

The modules import only pure standard/Pydantic/turn-types dependencies; no network,
database, MCP, web or production modules are imported and no production module
references these P0/P1 modules.

## Fixture protocol

`turn-v1.examples.json` pins `fixture_version: 1`, `contract`, `schema_version` and
`contract_sha256`. Each case has `id`, `expect` (`valid` or `invalid`), `text`,
`wire`, and `note`. Valid cases carry `expect_kind` (and optionally
`expect_language`) and must decode to `ProposedTurnV1`; invalid cases carry
`expected_code` and must decode to `InterpretationFailure` with that code. The suite
includes at least 8 valid act kinds and at least 20 invalid cases covering each
contracted failure class, including huge integers, missing discriminators, wrong
evidence roles and invalid/mixed envelopes. Valid fixtures now distinguish
structural validity from semantic acceptance: `under 160` is exclusive, budget
scope stays `unspecified` for later clarification, and line targets remain
explicit rather than assuming a result card is an owned cart line.

## Scope stop line

This freeze authorizes P0 + P1 only: pure contract and interpreter adapter with no
production integration. P2–P7, route/state integration, default activation, live
provider calls, Render/Neon changes, external publication, merge and deployment
require separate explicit approval and independent safety/integrity review.
