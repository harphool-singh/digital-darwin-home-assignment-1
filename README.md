# Digital Darwin Home Assignment

This repository contains the code and data for Sections A and B of the assignment. The Section C design is a separate Word deliverable.

## Contents

- [`section_a/`](section_a/README.md) — Saathi Mart multi-agent MCP application, SQLite fixtures, 30 help articles, 20 evaluation cases, tests, and evaluator.
- [`section_b/`](section_b/README.md) — synthetic English and Hinglish complaint data, LoRA training notebook, prediction and evaluation scripts, saved results, and attention implementation.

## Section A: Saathi Mart MCP

Use Python 3.11 as required by the assignment. From `section_a`, install `requirements.txt`, configure the model endpoint in a local environment using `.env.example`, then run `python -m unittest discover -s tests -v` and `make eval`. Live evaluation requires `LLM_BASE_URL` and `LLM_MODEL`; set any API key locally and do not commit it. The checked-in evaluation output records that live cases were blocked because no model endpoint was configured during verification.

## Section B: Complaint extraction

Use Python 3.11 in a fresh environment. From `section_b`, install `requirements.txt`, run `python -m unittest -v test_scratch`, and follow its README for prediction and evaluation commands. The saved synthetic test-set results are:

| Model | Valid JSON | Valid schema | Field F1 | Exact match |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 100.00% | 100.00% | 54.93% | 1.50% |
| Qwen3-0.6B + LoRA | 100.00% | 97.50% | 92.77% | 70.00% |

These results use synthetic data and do not establish performance on real support traffic. The 100-example worksheet is at [`section_b/review_100.csv`](section_b/review_100.csv); the assignment's human review remains pending.

The published adapter is [`harphool17/hinglish-complaints-qwen3-lora`](https://huggingface.co/harphool17/hinglish-complaints-qwen3-lora), based on [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B).

## Verification notes

- Section A has 843 SQLite rows, 30 help articles, 20 test cases, and 13 passing tests. Its live evaluator still needs a configured model endpoint. Local checks ran with Python 3.12.10; run the final acceptance check on Python 3.11 as required.
- Section B has 1,600 training, 200 validation, and 200 test rows. Its six attention tests pass, and the reported metrics reproduce from the saved raw outputs.
- Section C is delivered separately as a four-page DOCX.

The assignment code ZIP and Section C Word file are separate submission attachments. The model adapter is hosted on Hugging Face; model weights are not stored here.
