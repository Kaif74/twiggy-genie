# P3/P7 authority and pure handoff

The interpreter proposal is evidence, never permission. The P3 compiler and P7
mapper are pure, synthetic-testable boundaries. Neither calls tools, changes
cart/profile state, issues capability tokens or confirms an order.

1. Build an admitted immutable turn context and run the P2 state resolver. The
   resolver's canonical resolution retains the exact admitted origin, proposal,
   context and utterance digest. P3 revalidates all fields and recomputes that
   same resolution against the same actual utterance and admitted context.
   Fabricated, expired, transferred, or altered resolutions are rejected.
2. Ground exactly one supported literal action independently of model-supplied
   targets, action, quantity, scope and budget. Reuse the existing deterministic
   whole-clause cart-action, money and duration parsers. Explicit SKU, eligible
   current result, or unique own cart line supplies the actual target. Ambiguous,
   hypothetical, quoted, mixed, trailing cancellation, fractional/negative and
   unsupported operations require clarification; no partial compound edit.
   Numeric selectors, venue names, money and time are not counts. Arithmetic
   distinguishes total, increment, decrement and multiplication. A swap retains
   the source quantity unless an independently supported complete command says
   otherwise. Unproven pending cart operations are not mapped: request a
   complete grounded command. Budget pending fields may be carried only through
   canonical P2 lineage and independently literal scope/amount answers.
3. Read bounded current authoritative facts, not model suggestions, for every
   affected line, exact SKU, price, availability, venue identity, city and
   relevant policy. Menu facts may be incomplete; never imply a global rank or
   prove a missing venue from the partial snapshot. Missing necessary facts
   fail closed. Check current basket arithmetic, one-restaurant restriction,
   declared diets/allergens, contributor-owned or shared member diets, delivery
   city, ETA, explicit money range and originating result constraints. Explicit
   new SKU commands do not use unrelated old browse filters. Existing cart
   limits and saved limits remain authoritative; a one-use approval is not
   spend capacity. Removing a conflicting own line remains corrective, without
   implicitly clearing other durable blockers. Neither profile policy nor saved
   budget is changed by this module.
4. An otherwise eligible compiled hypothetical contains an excluded server-only
   canonical resolution and authoritative-facts fingerprint. They are not
   provider fields, telemetry or wire capabilities. Keep the intact typed
   object between P3/P7; dumping and reconstructing it does not carry authority.
   P7 revalidates the complete context and facts, requiring an exact current
   fingerprint and independently recompiling the canonical resolution. It
   rejects a changed request, actor/group/view/cart, generation/revision,
   context, price, policy, quantity, venue, target, origin or evidence.
   Contradictory write request fields and missing proof are rejected.
5. A successful P7 mapping is still only an inert typed request for the existing
   commerce adapter. Real execution must retain its own fresh transaction,
   actor/role/policy revalidation, receipt/idempotency and existing confirmation
   and one-use approval gates. The fingerprints are consistency checks across
   trusted server components, not authentication of external payloads.
   No generalized checkout, clear-cart, bulk operation, or saved-profile setter
   is enabled by these pure modules.

Activation, actual provider parity, unsupported language and menu semantics, and
the final guarded commerce integration remain separate reviewable phases.
