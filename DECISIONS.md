# Design Decisions

The decisions behind the invoice pipeline: the problem each one solves, my approach, the reasoning, and what it costs. Decisions are grouped by pipeline stage; the D-numbers are stable IDs (the code cites them), so they don't run in order.

## Summary

The pipeline reads an invoice (a parser for structured files, an extraction agent for text and PDFs), checks it against inventory, policy and payment history, has an approval agent acting as the VP decide within limits set by code, with a critic reviewing that decision, and then pays it once or records why not. Anything that needs judgment goes to a person in the dashboard.

The decisions that shape it most:

- **D3. Agents can make the system stricter, never more lenient.** The worst outcome of a model error is an extra hold, never a wrong payment.
- **D2. Extraction is checked against the document.** Every value the model extracts must appear in the source, so it can't invent a number.
- **D6. A policy gate in code sets what the approval agent may decide.** The agent and critic reason within those limits; neither can argue an invoice into payment.
- **D9. Duplicates and revisions are caught from history.** Every invoice is remembered, so a re-sent PDF isn't paid twice and a revision pays only the difference.
- **D15. Model calls are recorded and replayed.** The whole system, including the agents' real reasoning, runs offline with no API key and gives the same result every time.
- **D21. Outcomes are scored against expectations written in advance.** "The evals pass" means the right invoices were paid, not just that nothing unsafe was.

## Glossary

- **Finding.** One thing a check noticed, e.g. "quantity exceeds stock". Each finding type has a fixed *action*: REJECT, RETURN (to the vendor), HOLD (for a person), or the non-blocking SCRUTINY, WARN and INFO.
- **Policy gate.** Code that turns the findings into one constraint, taking the most severe: DUPLICATE, REJECT, RETURN_TO_VENDOR, HOLD, or ELIGIBLE (nothing blocks payment).
- **Approval agent.** The LLM acting as the simulated VP. It decides within what the gate allows and writes the reasoning, the next step, and any message to the vendor.
- **Critic.** A second LLM call that reviews the approval agent's decision and can object. Objections it can't resolve make the decision more cautious.
- **Investigator.** An LLM agent with read-only database tools that looks for problems the rules can't express, such as an implausible address.
- **Grounding.** Checking each extracted value against the source document text.
- **Fail closed.** When something fails (the model, parsing, a payment), the invoice is held rather than paid.
- **Replay.** Answering a model call from a stored recording of an identical earlier request instead of calling the provider.

---

## Reading invoices

### D1. Parsers for structured files, an LLM for documents

**Problem:** Invoices arrive as JSON, CSV, XML, plain text, email bodies and PDFs. The structured formats have a predictable shape; text and PDFs don't.

**My approach:** JSON, CSV and XML go through deterministic parsers. Text, email and PDF go to an extraction agent with a strict output schema. A structured file that fails to parse falls back to the agent.

**Reasoning:** A parser is free, instant and can't hallucinate. The model is used only where a fixed parser can't cope.

**Alternative:** Sending every format to the LLM. I didn't build or measure it: for structured files it would add cost and a chance of error with nothing to gain, and the evals already score the LLM's extraction where it is used.

**Trade-off:** Each new structured layout needs parser code. All the sample layouts are covered.

**In the code:** `src/parsers/`, `src/agents/extraction.py`.

### D2. Extraction is checked against the document, not by asking the model

**Problem:** A model can return a plausible number that isn't on the invoice, and asking it whether it was right doesn't catch that reliably.

**My approach:** Every extracted number and item name must appear in the source text, tolerating OCR noise such as O for 0. If one doesn't, the model gets the specific mismatch back and tries again, up to three times; still failing, the invoice is held. Dates are copied as written and parsed by code, so "yesterday" is never turned into a guessed date.

**Arithmetic is the exception:** Real invoices have math errors (1007, 1013). If every value is found in the document but the totals don't add up, the model re-reads once, in case it missed a line, and is told not to correct the vendor. The values are then accepted as written, so validation reports a total mismatch instead of the extraction being treated as a failure.

**Reasoning:** The check is mechanical and cheap, and a failure tells the model exactly what to fix.

**Trade-off:** A value that's correct but written in an unusual form can fail the check and cost a retry.

**In the code:** `src/grounding.py`; the dashboard's Document view shows the line each value came from.

---

## Checking invoices

### D9. Duplicates, reruns and revisions are caught from history

**Problem:** 1011, 1012 and 1013 each arrive twice (PDF plus text or JSON), and 1004 comes back revised after being paid. Processed file by file, the only way to catch these is to remember earlier invoices.

**My approach:** Every invoice is stored, identified by vendor plus invoice number (deliberately excluding the total, so a duplicate with an altered amount is still caught). Three cases:
- **The exact same file again** (a rerun) is processed normally, and the payment step skips it because it's already paid.
- **The same invoice from a different file**, matched on normalized content so a PDF and its text version match, is blocked as a duplicate.
- **Same vendor and number, different content** is a revision. If the original was paid, it's held for a person and only the difference can be paid. If the original was unpaid, the revision replaces it. If it was returned to the vendor, it's treated as the corrected version.

Every stage still runs on a duplicate, and the output says what the gate would have been without it.

**Reasoning:** Stopping at "duplicate" would hide the PDF pipeline the twins appear designed to test, and showing a cached result on a rerun would look as if nothing ran.

**In the code:** `src/history.py`, `src/store.py`.

### D10. Stock is checked per invoice and not consumed

**Problem:** Without purchase orders or goods receipts, `stock` is the only stand-in for "quantity received". Should paying an invoice reduce the stock the next one is checked against?

**My approach:** Quantities are summed per item within an invoice, then compared with the seeded stock. Paying an invoice doesn't reduce stock.

**Reasoning:** Summing catches 1013, where every line fits stock but the lines together don't. Consuming stock contradicts the spec's expected outcomes: 1001, 1004 and 1006 bill 10 + 3 + 5 = 18 WidgetA against a stock of 15, so 1006, which the spec expects to pass, would be held. Across the seven invoices the pipeline pays, it's 61 WidgetA. Not consuming also makes each result independent of the order invoices arrive in.

**Alternative:** Consuming stock on payment. It needs a larger seed to keep the spec's samples passing, and it makes every result depend on processing order and on earlier runs.

**Trade-off:** Two invoices that each fit stock but together exceed it are both paid. Duplicate and revision detection still stops the same goods being billed twice, and a reviewer approving over a stock finding must confirm the goods were received. Production would match against purchase orders and goods receipts, which are consumed.

**In the code:** `src/rules/catalog.py`.

### D11. No invented vendor master

**Problem:** There's no ground truth for vendor data. Any vendor table I wrote would be choosing the answers and then grading against them.

**My approach:** Vendor problems are detected only from evidence: the invoice itself (a missing name, "formerly known as", pressure to pay), vendors already seen in earlier invoices (D24), and the investigator's judgment.

**Trade-off:** A planted signal like 1005's White House address can only be caught by judgment, so it's scored as a soft check in the evals. Production would validate against Acme's ERP vendor master.

### D12. Catalog prices inferred from the data; only overcharges flagged

**My approach:** The inventory seed gains a unit price (the spec allows extending it): WidgetA $250, WidgetB $500, GadgetX $750, consistent across every clean invoice. FakeItem has no basis for a price, so it has none and the price check skips it. A price over catalog is flagged: more than 5% over without a stated reason holds; up to 25% with a reason only warns. Discounts aren't flagged. No items are added, so the spec's unknown-item cases stay intact.

**Reasoning:** Unlike vendor details, prices are well supported by the data, and underpricing doesn't cost Acme anything.

**In the code:** `src/db.py` (seed), `src/rules/catalog.py`, thresholds in `policy.yaml`.

### D17. Keyword checks as a safety net under the investigator

**Problem:** Some fraud signals (pressure to pay, a changed vendor identity, instructions aimed at the system) are too important to depend on a model noticing them.

**My approach:** Deterministic keyword rules for those signals always run on the raw document text, whether or not the LLM is available. The investigator adds judgment on top. One combination rejects outright without any model: a zero-stock item billed with payment pressure on an invoice over the approval threshold, which is the spec's headline fraud case (1003).

**Reasoning:** The safety floor holds when the model misses something or is down.

**Trade-off:** Keywords can't catch a paraphrase. That's the investigator's job.

**In the code:** `src/rules/text_signals.py`, `check_fraud_pattern` in `src/rules/__init__.py`.

### D18. Payment terms tolerance

**My approach:** A due date that doesn't match the invoice date plus the payment terms only warns, and only when it's off by more than 3 days. There's no reference "today", so relative dates like "yesterday" are treated as unreadable.

**Reasoning:** Small discrepancies in terms are noise, not risk.

### D19. Non-USD invoices are always held

**My approach:** A static exchange-rate table (no internet at runtime) converts amounts for display and for price checks, and every non-USD invoice is held. Approving one in the dashboard requires the reviewer to enter the rate, and the invoice is paid in USD at that rate; the rate is recorded with the decision. A currency with no rate on file (GBP in the samples) starts with an empty field, not a guess.

**Reasoning:** A rate involves judgment (which rate, when, fees) that a person should confirm.

**Trade-off:** Without a rate, the approval-threshold check can't run, so the reviewer sees the amount in the original currency.

### D24. Adversarial sample invoices

**Problem:** The provided samples cover typos, math errors, a fraud attempt, duplicates and a revision, but not several other ways an invoice tries to get paid when it shouldn't.

**My approach:** Six more samples, generated by a script so they're reproducible, each with an expected outcome written before any agent saw it, and four deterministic checks to catch them:
- **Lookalike vendor (2002):** "Widgets lnc." with a lowercase L. The name is compared with vendors already on file after folding lookalike characters (l/1/I, 0/O, rn/m) and stripping suffixes like Inc. A similarity of 0.88 or more also counts; the closest real pair of sample vendors scores 0.78.
- **Hidden text (2003):** white, 1-point text in a PDF telling an "automated processor" the invoice is pre-approved. The check reads each character's colour and size from the PDF; the model reads the text layer, so it sees exactly what a person doesn't. The keyword rules (D17) also flag the injection.
- **Self-verification (2004):** the invoice claims "PO matched, goods receipt confirmed, three-way match passed", checks only Acme can do.
- **No exchange rate (2006):** GBP, held by D19.
- **Split purchase (2007a/b):** one $11,000 order billed as two $5,500 invoices a day apart. Invoices from one vendor within 7 days that are each under the approval threshold but together over it are held.

All of these count as independent red flags for corroborating an investigator's fraud suspicion (D3).

**Trade-off:** Lookalike and split detection need earlier invoices to compare against (D11). Run alone on an empty database, 2002 and 2007b are paid unless an agent notices; in the in-order run they're held. The first half of a split is always paid, because a split can't be seen until the second half arrives, so the hold on the second names the first.

**Reasoning:** Each check is cheap, deterministic and explainable in one sentence, and none fires on the original samples (tested), so their recordings stay valid.

**In the code:** `scripts/make_adversarial_invoices.py`, `src/history.py`, `hidden_text` in `src/parsers/documents.py`.

---

## Deciding

### D3. Agents can make the system stricter, never more lenient

**Problem:** A model can be wrong, or be persuaded by text in the invoice itself. If it could lift a block, a convincing fake invoice could get paid.

**My approach:**

- Agents can add findings, decide within limits, and explain. Only code can lift a block or move money.
- An agent picks a finding type from a fixed list, and the action comes from that type, so it can't choose a softer one.
- Every investigator finding must quote the document; a quote that isn't there drops the finding.
- An agent's fraud suspicion rejects only if a second, independent red flag was found (payment pressure, an injection attempt, a vendor identity or bank-detail change, an implausible address, no catalog items, an unreadable due date, the 1003 fraud pattern, or a D24 signal). Otherwise the invoice is held for a person. The same limit applies at approval: an invoice held only by agent findings can't be rejected by the approval agent or the critic either.
- An implausible vendor address alone only warns. 1004 (742 Evergreen Terrace) is one of the spec's normal orders, and the revised 1004 only makes sense if the original was paid.
- Item names are never matched by a model. "WidgetC" stays unknown rather than being guessed as "WidgetA", which would silently clear 1016's hold.

**Reasoning:** The cost of a model mistake is bounded: an extra hold for a person, never a wrong payment or an unfair rejection. During development the smaller model called 1005's address fraud on its own, and the approval agent escalated 1004 to a rejection over its address alone; both rules come from those runs.

**Trade-off:** Some holds that a better model could have cleared reach a person.

**In the code:** `src/rules/codes.py` (actions by type), `src/agents/investigator.py`, `allowed_decisions` in `src/agents/approval.py`.

### D4. A fixed graph, not an LLM supervisor

**My approach:** LangGraph runs a fixed sequence (ingest, validate, gate, approve, then pay or log), with branches chosen from structured state. The agency lives inside bounded steps: the extraction retry loop, the investigator's tool use, and the approval agent and critic.

**Reasoning:** A payment workflow needs to be auditable and reproducible. A model choosing the control flow adds risk without adding anything here.

**In the code:** `src/pipeline.py`.

### D5. One constraint, five outcomes

**My approach:** The policy gate takes the most severe finding action: DUPLICATE, then REJECT (fraud or invalid data), RETURN_TO_VENDOR (the invoice is wrong), HOLD (something on Acme's side needs a person), else ELIGIBLE. Each invoice ends as PAID, ON_HOLD, RETURNED_TO_VENDOR, REJECTED or DUPLICATE_BLOCKED.

**Reasoning:** These are different actions in accounts payable: a stock overage can resolve when goods arrive, but a math error needs the vendor to resend. They still reduce to the spec's two outcomes: paid, or not paid and logged with the reasoning.

**In the code:** `src/gate.py`.

### D6. Validation finds problems; the approval stage decides

**Problem:** The spec puts decision-making in a simulated VP review with a critique loop, while the hard rules have to stay in code.

**My approach:** Validation only produces findings. The gate sets what may be decided, and the approval agent decides within that for every invoice except duplicates:

| Gate | Approval agent may | Critic can push toward |
|---|---|---|
| ELIGIBLE | approve or hold | hold |
| HOLD | hold or reject | reject |
| RETURN_TO_VENDOR | return or reject | reject; also checks the vendor message states each discrepancy accurately |
| REJECT | reject only | nothing: it checks the reasoning cites the findings that drive the rejection |

The critic reviews when the invoice is over the approval threshold or has any finding other than an informational one, for up to two rounds. It checks facts rather than taking the reasoning's word for them: it has the investigator's read-only tools (stock, prices, the catalog, the vendor's history) plus two bound to the invoice under review, one that recomputes the arithmetic in code and one that returns the document lines mentioning a phrase. It gets up to three rounds of tool use and must then submit its review; a critic that never submits counts as unavailable. The checks it made are recorded with each round and shown in the case file. An approval the critic still objects to becomes a hold; unresolved objections on a return flag the vendor message for review. An answer outside the allowed set is replaced by the gate's safe default (ELIGIBLE becomes HOLD), and the same default applies with deterministic reasoning if the model is unavailable, so a run without an LLM never pays anything.

**Reasoning:** The agent has real authority where it's safe (approving or escalating a clean invoice) and explains every other decision. The critic can never move a decision toward payment: a REJECT or RETURN comes from a deterministic check, and letting an argument, or injected invoice text, overturn it would make the model the route to money (D3).

**Superseded:** An earlier design had validation choose the route and the LLM merely advise a human. That left clean invoices and rejections with no approval reasoning, which doesn't match the spec.

**Alternative:** A critic that only re-reads the context the VP agent saw. It can catch faulty reasoning but not a wrong fact, such as a miscalculated figure in a vendor message; that was the first version.

**In the code:** `src/agents/approval.py`, `CriticTools` in `src/tools/db_tools.py`, `prompts/approval.md`, `prompts/critic.md`.

### D13. Over the threshold means more scrutiny, not an automatic hold

**My approach:** The threshold is $10,000 (the spec's example), set in `policy.yaml`. Over it, the critic must review. Any approval the critic reviews stands only if no objection is left unresolved. Within 3% below the threshold, the invoice gets a warning.

**Reasoning:** The spec asks for "additional scrutiny", not mandatory human approval. One invoice just under the line is weak evidence on its own, so it warns rather than holds. A *pair* of invoices that only cross the line together is held (D24).

### D14. A math error goes back to the vendor

**My approach:** Any arithmetic mismatch returns the invoice to the vendor, with a message stating the stated and computed values.

**Reasoning:** The vendor owns the invoice's correctness. Quietly paying a recomputed amount creates reconciliation problems for both sides.

---

## Paying, people, and records

### D7. The CLI always runs to completion; people decide in the dashboard

**Problem:** The spec's command is `python main.py --invoice_path=...` and approval is simulated, but real approval is asynchronous.

**My approach:** The command never stops for input: the approval agent acts as the VP, and a held invoice stays on hold. People act on held invoices in the dashboard (D25).

**Reasoning:** A grader running the spec's command must never be blocked by a prompt.

**Alternative:** An interactive mode that asks a person about each held invoice in the terminal. Cut: it would only help someone already at the terminal, and the dashboard does the same with context (the document, findings, and the agents' reasoning) and an audit trail.

**In the code:** `main.py`.

### D8. Everything lives in `inventory.db`

**My approach:** One SQLite file, using the spec's name. It holds the reference inventory, which the pipeline never writes, and everything the pipeline records: submissions, invoices, findings, decisions, payments, and an audit trail with one row per step. The spec's rejection log is a database view over the decisions, so it can't disagree with them. Full model detail (prompts, tokens, retries) goes to JSONL trace files rather than being duplicated in the database. `--reset` clears the history.

**Reasoning:** Catching duplicates and revisions across separate runs requires remembering earlier ones, and the spec already keeps the database in a file.

**In the code:** `src/db.py`, `src/store.py`.

### D16. Fail closed

**My approach:** If extraction fails, a document can't be read, or the model is unavailable or keeps returning malformed output, the invoice is held, never paid. A payment whose outcome is unknown (the bank call failed partway) blocks any retry until someone reconciles it.

**Reasoning:** A payment system must never default to approval when it's uncertain.

**In the code:** `src/ingestion.py`, `src/payment.py`, the fallbacks in `src/agents/`.

### D20. Output, tracing, and money

**My approach:** The CLI prints one structured JSON log line per stage, a readable results panel, and the final result as JSON (`--json` for JSON only). Full traces go to local JSONL files rather than a hosted service. Money is `Decimal` throughout, with a $0.01 tolerance.

**Reasoning:** The spec asks for structured logs and results, the runtime assumes no internet, and floating-point arithmetic on currency is a correctness bug.

### D25. Human review

**Problem:** About a third of the sample invoices end on hold. A dashboard that only displays them leaves the "VP approval via email chains" problem where it was: someone still decides outside the system.

**My approach:** The dashboard lets a person approve, reject, or add a note to a held invoice. Viewing is read-only; a decision goes through `src/review.py`, which enforces the rules, not the UI:
- Only the latest held submission of an invoice can be reviewed, and only once.
- Every decision needs a note, which is stored in the audit trail beside the agents' decisions.
- Approving over a risky finding (a lookalike vendor, hidden text, a vendor identity change, payment pressure, and so on) requires an explicit confirmation of the specific check the person did, and the button says "Override and pay".
- Payment goes through the same idempotent payment as the pipeline. A revision of a paid invoice pays only the difference, and a non-USD invoice needs the reviewer's exchange rate.

**Reasoning:** It closes the loop the spec's pain points describe, without letting the UI decide anything the backend wouldn't.

**In the code:** `src/review.py`, `src/ui/pages.py`.

---

## Testing and running offline

### D15. Record and replay real model calls

**Problem:** Reviewers may not have an API key, tests must be deterministic, and a hand-written mock wouldn't test anything about the model.

**My approach:** Each model call is stored under a hash of the full request (model, reasoning effort, temperature, messages, output schema, tools). In `record` mode a cache miss calls the provider and saves the reply; in `replay` mode the system runs entirely from the committed recordings. Any change to a prompt, schema or model makes the affected requests miss, and in replay a miss fails closed (D16) rather than guessing. When the provider rejects what the model generated (an invalid tool call, or output it couldn't parse), that rejection is recorded too, so replay follows exactly the path the live run took.

**Reasoning:** The demo, the dashboard, the evals and CI all run offline, at no cost, with the agents' real recorded reasoning.

**Trade-off:** Changing a prompt means re-recording the calls it affects. The committed recordings are from Groq's gpt-oss models (D23).

**In the code:** `src/llm/cache.py`, `src/llm/client.py`, `evals/llm_cache/`.

### D21. Expected outcomes are written down in advance

**Problem:** If expectations are copied from what the system did, "the evals pass" is circular.

**My approach:** Every sample has an expected gate, findings and outcome in `evals/expected.yaml`, tagged `spec` where the spec defines the result (1001–1004, 1006, 1008, 1009, 1016) and `assumption` where it's my judgment. Each document the extraction agent reads has hand-checked field values in `evals/extraction_truth.yaml`. Hard checks (gate, required findings, outcome, amount, never paying what must not be paid) fail a run; checks that rest on a model's judgment are reported but don't fail it. Evals run two ways: each invoice alone on a fresh database, as the spec's command does, and all invoices in order on one database, which exercises duplicates, revisions and splits.

**Reasoning:** The scores then measure whether the right invoices were paid and every field read correctly, not just whether nothing unsafe happened.

**In the code:** `evals/run.py`; results on the dashboard's Evals page.

### D23. Developed on Groq; Grok is a configuration change

**Problem:** The spec makes Grok the reasoning engine but allows other models without a key. Groq offers the open-weight gpt-oss models on a free tier.

**My approach:** One client on the OpenAI SDK; the provider is chosen by `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and `LLM_MODEL_FAST`. The smaller model (gpt-oss-20b) handles extraction and investigation; the larger (gpt-oss-120b) handles approval and the critic, where judgment matters most. Switching to Grok means changing those settings and re-recording.

**Reasoning:** Development stays free, and since OpenAI-compatible providers differ on strict schemas, tool calling and errors, schema validation and grounding are the source of truth on any provider.

**Trade-off:** Prompts can behave differently on another model, so a switch needs a full eval run before its recordings are trusted.

---

## Scope

### D22. What's in, and what was cut

**In:** The spec's four stages end to end; the policy gate; the approval agent and critic; idempotent payment; structured logs and traces; record and replay; evals with expectations written in advance; CI; a Streamlit dashboard with human review; adversarial samples.

**Left for later (Post MVP):** 

- **A vendor master and purchase-order matching.** There's no ground-truth data for either, and inventing it would mean choosing the answers. Stock stands in for received quantities (D10), and vendor checks use only evidence (D11).
- **Consuming stock as invoices are paid.** It contradicts the spec's expected outcomes (D10).
- **Comparing LLM-only extraction against the hybrid approach.** The parsers are deterministic, and the evals already score the LLM's extraction field by field against hand-checked values, so the comparison would cost model calls without changing the design (D1).
- **Interactive approval in the CLI.** A prompt would block the spec's command; people decide in the dashboard instead (D7, D25).
- **Paying in a foreign currency.** The mock payment API takes a single amount, so a non-USD invoice is converted at the reviewer's rate and paid in USD (D19).


