# Twiggy Genie walkthrough

## Five-minute demo

Start with [health](https://twiggy-genie-a4yq.onrender.com/api/health). Wait for HTTP 200 and `ready: true` before opening the [chat](https://twiggy-genie-a4yq.onrender.com/). Allow up to two minutes after inactivity. Use a synthetic Bengaluru guest with a vegetarian diet, no allergens and a saved budget of ₹1,000. Keep tokens and account details off screen. Use a fresh guest for each section.

| Time | Action | What to show |
| --- | --- | --- |
| 0:00–0:40 | Open the chat and profile. | React streams replies and tool activity. The Python agent uses the same authenticated MCP tools available to other clients. |
| 0:40–1:45 | Ask `Show me desserts for two under ₹500`, then `30 min se kam mein aa jayega?` | Look for desserts with a combined price below ₹500 and ETA below 30 minutes. No item should enter the cart. If nothing qualifies, explain why the constraint matters and relax it explicitly. |
| 1:45–2:40 | In a fresh guest send `add D0001`, then `Keep this whole order under 200`, `review cart` and `yes`. | The existing ₹343 dosa cannot be ordered. The cart limit is ₹199 and the saved budget is unchanged. An old approval cannot override that decision. |
| 2:40–3:50 | In another fresh guest send `add D0601`, `add D0618`, `swap the paneer for something less spicy`, then `Kadai Paneer`. | Show that the agent asks which item to replace, preserves the other line and presents an updated preview. Explicitly confirm one simulated order, then cancel immediately and check order history after refresh. |
| 3:50–5:00 | Open the [evaluation table](../README.md#evaluation-results) and [architecture](../ARCHITECTURE.md). | Explain a failure, the code change and the regression test. Distinguish real provider calls, deterministic operations and requests the catalogue cannot satisfy. |

## Questions to practise

### Why does the confirmation ID live in code?

A conversation can express consent, but it cannot enforce a database invariant. [Commerce](../genie/commerce.py) locks the cart, checks the owner and recalculates eligibility and total. Preview binds a random token to the cart snapshot, destination and profile versions for five minutes. The preview record stores the token digest. Placement locks and rechecks the snapshot. A stale, foreign or expired preview fails. Above ₹2,000 the first approval issues a second challenge with at most two minutes remaining. Exactly ₹2,000 takes one approval. Retrying a completed request with the same request ID recovers the receipt.

An independent MCP client controls the human dialogue. The server can enforce a valid preview and approval sequence. It cannot prove that a human actually saw the prompt in an arbitrary third-party client.

### How does Genie decide when to ask?

[Browse context](../genie/browse.py) carries structured filters between searches. [Cart actions](../genie/cart_actions.py) resolve explicit edits against owned lines. The model can suggest intent fields. Server-side checks determine what can change. A unique match can be edited, multiple matches require clarification and checkout always requires a current preview. An edit between the question and its answer invalidates the old selection. Explain the purpose of separate chat generation and cart revision in [replay handling](../genie/chat_replay.py).

### Describe one failure you fixed

A customer first asked for desserts and then asked whether delivery could take less than 30 minutes. The price parser read the abbreviation in `30 min se kam` as an incomplete minimum price. It asked for rupees. The fix distinguishes a duration from a price floor like `min ₹180`. Strictly under 30 means at most 29 whole minutes. The [conversation tests](../tests/test_typed_browse_task.py) check the resulting dishes, quantity, total budget and empty cart. The [money tests](../tests/test_money_parser.py) also cover malformed prices. Demonstrate the same distinction using a different phrase.

### What do the evaluation numbers establish?

The 40 supplied rows include repeated prompts with different profiles. The additional 60 cases include simulated customer turns, direct MCP challenges and isolation checks. Each case gets fresh state. The runner checks actual cart and order records after each turn. Six catalogue gaps remain visible in the denominator. A model-enabled run still uses deterministic checkout and protocol calls. A clean run cannot guarantee results on unseen tasks.

### What would you change before a larger rollout?

Measure startup after idle time separately from warm turn latency, choose hosting capacity for the required availability, track fallback rates and test real speech on the target devices. Document any remaining provider and browser limitations.
