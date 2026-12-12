# Section A | Saathi Mart support

This Python 3.11 application reads English and Hinglish grocery complaints, checks SQLite records and Markdown help articles through MCP, and drafts a cited reply. The SQLite database contains 120 fictional customers, 240 orders, 478 order items and five refunds (843 rows). There are 30 help articles, including eight in Hinglish.

## Install

Run commands from `section_a/`. Create a Python 3.11 environment, activate it and install the pinned MCP SDK. The model client uses Python's standard library.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, use `python3.11 -m venv .venv` and `source .venv/bin/activate`. For offline domain and agent tests, the Python standard library is sufficient. The transport integration test runs when MCP is installed.

## Configure the model

Set the following environment variables in the shell that launches the runner. The client appends `/chat/completions` to the base URL. Use the model ID served by your own OpenAI-compatible endpoint. The example below uses a locally running Ollama installation with the named model already pulled.

```powershell
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "qwen3:4b"
$env:DATA_DB = (Resolve-Path data/support.sqlite).Path
$env:DOCS_DIR = (Resolve-Path data/docs).Path
```

Use `LLM_API_KEY` for a provider requiring authentication. The program reads the process environment. The supplied `.env.example` lists variable names. The two data paths default to the included fixtures. Override them to test another conforming database or article directory. A live model must be able to follow JSON instructions. Agent decisions use structured text, so native function calling is optional.

## Run and test

```bash
python -m app.run --input data/cases.jsonl --output out/
python -m unittest discover -s tests -v
make eval
```

On Windows without Make, `python -m app.evaluate` runs the same evaluation. With external cases substitute their file path in the first command, for example `python -m app.run --input cases.jsonl --output out/`. A missing request timestamp defaults to the current IST time. Each case produces a row in `out/results.jsonl` and a trace in `out/traces/<case_id>.jsonl`. Each trace step records the agent, event, tool, arguments, status and elapsed milliseconds for tool results or failures. The final event includes the model-call count. Results are written to temporary files before replacement.

Example input

```json
{"case_id":"demo","input":{"text":"O001: One milk packet arrived damaged. How much is refundable?","as_of":"2026-12-01T10:00:00+05:30"}}
```

The original basket has two milk packets at ₹60 each and one bag of rice at ₹180. One packet accounts for 60/300 of the ₹30 coupon, or ₹6. The expected refund is ₹54. Refunding the entire basket within both time windows yields ₹300 − ₹30 + ₹20 delivery = ₹290. The program calculates a quote and drafts a reply. The database is opened read-only.

## Agent and MCP design

| Component | Responsibility | Tools available for selection |
|---|---|---|
| Orchestrator | Read the customer request, create a case-specific plan, collect notes, verify and combine findings | Delegation to all three specialists |
| Triage agent | Interpret language, identify category and priority, retrieve support guidance | `kb_search`, `kb_get_article` |
| Account agent | Resolve customer and order references, inspect prices, quantities and earlier refunds | `customer_get`, `orders_list`, `order_get`, `refunds_list` |
| Policy agent | Select checks for affected items, refund amounts, Gold benefits and escalation | `check_refund_eligibility`, `compute_refund_amount`, `escalation_check` |

The runner starts three independent stdio subprocesses with the Python MCP 2 SDK. Tool descriptions and input schemas come from each server's discovery response. A specialist receives its goal, shared notes, prior results and its tool catalog. It can request zero or more tools, inspect their results and make another decision within the case budget. The roles limit which server each specialist can use. The LLM selects the tools and arguments for the individual complaint.

Handoffs use `from`, `to`, `goal` and `inputs`. Facts and trace history are isolated per case. The orchestrator reserves one of at most ten LLM calls for synthesis. A failed tool call is retried once. A second failure produces an abstention with a reason. A malformed JSONL record or a failed case does not stop the rest of the batch. The final validator checks output labels, the 100-word limit, citations and the supporting policy checks for priced claims.

## Policy and evidence

- Compare the case time with the delivery timestamp. Exactly 48 hours for perishables and seven days for other items are inclusive. A pre-delivery claim is ineligible.
- Use decimal arithmetic for proportional coupons. Calculate each selected unit's share from merchandise value, exclude expired lines, add the delivery fee for an entirely eligible full-order refund and round once to paise.
- Check Gold membership through its expiry date in IST. The Gold benefit applies to otherwise eligible claims. Escalation takes precedence over promising immediate credit.
- A claim above ₹5,000 triggers escalation. Exactly ₹5,000 is within the value threshold. For the fourth-refund rule, include refunds from any order belonging to the same customer in the interval from 30 days before the request, inclusive, to the request, exclusive.
- The policy tools accept quantities keyed by SKU. Omitted quantities denote a claim covering the entire order. Item-level refund history cannot be reconstructed from the given refunds table. Historical refund queries report ledger records and do not establish bank settlement.
- KB search ranks lexical matches with document-frequency weighting and a title boost. Articles must be read before their identifiers become available as citations. The SQLite records provide the evidence IDs for account and policy tools. Unseen paraphrases and ambiguous complaints depend on the configured model's reasoning.

## Evaluation

The 20 inputs are in `data/cases.jsonl`. Independently specified expected classifications, refund amounts, priorities, required evidence and reply checks are in `data/expected.jsonl`. The runner does not read the answer key. Coverage includes both deadline boundaries and one second beyond each, coupon allocation, a mixed basket, valid and expired Gold, a fourth prior-history claim, refund status, missing references and unavailable information.

| Metric | Calculation |
|---|---|
| Answer accuracy | Fraction of cases matching the expected status, category, priority, eligibility, amount and short reply-content checks |
| Correct abstained answers | Number of labeled abstentions correctly resolved with the expected answer content |
| Sub-agent accuracy | Fraction whose trace contains the expected set of outgoing delegations |
| Tool-choice accuracy | Fraction with a successful tool call from every expected tool group |
| Citation accuracy | Fraction covering the required evidence groups with all cited identifiers present in the trace |

A group can accept several relevant articles or equivalent tool choices. Reply checks use keywords and can miss valid paraphrases. Tool-choice and citation coverage allow extra relevant retrieval. Review the trace alongside aggregate scores. Service failures never count as correct abstentions. If every case fails before evaluation, the report marks the run blocked and leaves accuracy metrics null. The report is written to `eval/results.json`, with per-case outputs and traces alongside it in `eval/run/`.

Local verification on 12 December 2026 confirmed 843 SQLite rows, 30 help articles and 20 labeled test cases. All 13 unit tests pass with MCP 2.3.0, including a stdio smoke test that discovers all nine tools and calls representative tools from the three real servers. The live evaluation is still blocked because no `LLM_BASE_URL` or `LLM_MODEL` is configured. `eval/results.json` therefore has null accuracy metrics and 20 blocked cases; it is not a model-accuracy result. The checks ran on Python 3.12.10 because Python 3.11 is not installed in the current environment. Run the final acceptance check on Python 3.11 with an OpenAI-compatible model configured. Domain tests use the actual SQLite and article files. Agent tests inject scripted decisions to verify retry, delegation, failure isolation, evidence checks and the call budget.

To regenerate the SQLite fixture, use `python generate_db.py --output another.sqlite`. This accepts a new path so an existing database is preserved.
