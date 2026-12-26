# Twiggy Genie Turn Contract v1 (P0/P1 freeze)

- Contract name: `twiggy.genie.turn`
- Schema version: `1`
- Tool/function name: `propose_turn`
- Canonical schema: [`turn-v1.schema.json`](./turn-v1.schema.json)
- Canonical schema SHA-256: `e08708cd3c656238d07427f1a6efbefb675fd5d87663ed6de05a42dd4557b4cb`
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

- All models are strict, frozen and `extra="forbid"`; booleans, floats and strings
  are never coerced into integers, and non-finite numbers are rejected.
- `schema_version` must be the exact integer `1` (not `true`, `1.0`, `"1"` or `2`).
- `language` is one of `en`, `hi`, `mixed`, `und`.
- `acts` has 1–3 discriminated acts; an unknown `kind` is rejected.

### Evidence

Every act and every changed slot uses typed `Evidence`:

- `quote`: 1–160 non-blank characters, no NUL, control characters or surrogates.
- `role`: `action`, `subject`, `target`, `quantity`, `money`, `time`, `rating`,
  `scope`, `negation`, `ack` or `correction`.
- `occurrence`: optional 0-based non-negative integer (max 1000).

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

### Browse refinements and patches

`BrowsePatch` has eight nullable slots: `money`, `subject`, `quantity`, `duration`,
`rating`, `venue`, `diet`, `ranking`. Each slot patch is one of:

- `{"kind": "keep"}`: leave inherited context unchanged.
- `{"kind": "clear", "evidence": {...}}`: explicit slot relaxation, evidence required.
- `{"kind": "set", "value": ..., "evidence": {...}}`: replace the slot.

`RefineAct` requires at least one non-null patch; absent slots are not cleared.

### Typed domains

- Counts (`set_total`, `add`, `increment`, `decrement`): integer `1..100`.
- Multiply factor: integer `2..100`.
- Money: INR only (currency defaults to/only `INR`), bounds `0..1,000,000`,
  at least one bound, `minimum <= maximum`, equal strict bounds rejected. Scope is
  `total`, `unit` or `remaining`.
- Budget changes: scope `order_hard_cap`, `saved_profile`, `group_limit`,
  `browse_filter`, `unspecified`; change `set`, `raise_by`, `lower_by`,
  `unspecified`; optional `amount` (INR integer) and `amount_evidence` must be
  paired; `action_evidence` is required.
- Rating bounds: `0..5` (finite numbers; no strings/booleans/non-finite values).
- Duration: `minimum_minutes` `0..1440`, `maximum_minutes` `1..1440`, coherent.
- Targets (public presentation aliases only): `named_dish`, `explicit_code`
  (`D` + exactly four digits), `displayed_ordinal` (`1..3`), `current_single_result`,
  `single_own_line` (`L1..L20`), `named_own_line`, `unresolved`.

### Minimal turn context (server-owned input)

`MinimalTurnContext` is a bounded, presentation-only snapshot supplied by the
server; it is never persisted or model-authored:

- `language_hint`: `en`, `hi`, `mixed`, `und`.
- `browse`: query (max 90 chars), constrained slots, and slot provenance from
  `explicit` or `inherited` over the eight read slots; provenance slots unique.
- `visible_options`: at most 3 (`O1..O3`), label, restaurant, unit price, ETA,
  quantity, INR.
- `visible_own_lines`: at most 20 (`L1..L20`), label, quantity, line total, INR.
- `pending`: optional nonfinancial pending kind and safe `missing_field` name.

Private IDs, tokens, keys and unknown fields are forbidden.

## Strict decoding and failure taxonomy

`decode_wire_output` accepts an OpenAI-shaped response object, raw JSON text or
UTF-8 bytes. `decode_proposal_json` accepts strict proposal JSON. Invalid provider
output never raises and never falls back to another parser or provider.

Parser rules: bounded size, valid UTF-8, strict JSON only, no duplicate keys at any
depth, no `NaN`/`Infinity`/overflowing numbers, bounded nesting depth, no trailing
JSON content, object root only, single function call named exactly `propose_turn`,
and valid arguments.

Failure codes are typed on `InterpretationFailure(code, stage, http_status, message)`:
`invalid_input`, `configuration`, `timeout`, `provider_auth`,
`provider_rate_limited`, `provider_bad_request`, `provider_unavailable`,
`provider_http_error`, `adapter_error`, `replay_miss`, `empty_output`,
`malformed_json`, `trailing_json`, `duplicate_key`, `non_finite_number`,
`nesting_too_deep`, `invalid_encoding`, `non_object_json`, `oversized_output`,
`invalid_proposal`, `invalid_schema_version`, `wrong_function`,
`multiple_tool_calls`, `missing_arguments`, `invalid_arguments`,
`invalid_response`, `no_tool_call`, `refusal`, `truncated_output`,
`evidence_not_grounded`.

Failure messages are fixed safe strings; raw provider bodies, exception messages
and hostile utterance/evidence text are never echoed. Reported HTTP failures keep
only bounded status mapping (401/403 auth, 408 timeout, 429 rate limit, 400/422 bad
request, 5xx unavailable, other valid statuses generic HTTP error; invalid status
values drop the status).

## Injectable pure adapter protocol

`interpret_turn(current_text, minimal_context, adapter)` validates input, calls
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
contracted failure class.

## Scope stop line

This freeze authorizes P0 + P1 only: pure contract and interpreter adapter with no
production integration. P2–P7, route/state integration, default activation, live
provider calls, Render/Neon changes, external publication, merge and deployment
require separate explicit approval and independent safety/integrity review.
