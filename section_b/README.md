# Section B – Hinglish complaint extraction

Extract six fields from English and Roman-script Hinglish order complaints. On 200 held-out synthetic messages, LoRA improved exact match from 3 to 140 correct records. Sentiment was the most frequent remaining error.

- [Published LoRA adapter](https://huggingface.co/harphool17/hinglish-complaints-qwen3-lora)
- [Base model](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Worked answers](answers.md) and [attention implementation](scratch.py)

## Install and run

Use Python 3.11 in a fresh environment. Run the following commands from `section_b` after activating it. The first prediction downloads the public model and adapter. A local copy of the published adapter folder also works as `--model-dir` when the base model is cached or accessible.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_scratch
python predict.py --model-dir harphool17/hinglish-complaints-qwen3-lora --input data/test.jsonl --output preds.jsonl
```

The input reader uses `id` and `input` and ignores any reference `output`. The script writes one UTF-8 JSON object per input record in the original order. The default batch size is 16 on CUDA and 2 on CPU. Set `--batch-size 1` for a smaller memory footprint.

Example input

```json
{"id":"demo","input":"Mera order ORD789123 Jaipur mein aaj deliver hua. Bill mein basmati rice ka charge hai lekin bag mein woh nahi tha. Could you check the packing list and tell me when you can send it?"}
```

Expected output

```json
{"id":"demo","output":{"intent":"missing_item","sentiment":"neutral","order_id":"ORD789123","product_name":"basmati rice","city":"Jaipur","amount_inr":null}}
```

The standard prediction command enforces the six-field schema. Unknown intents fall back to `other`, unknown sentiments to `neutral`, and absent or unusable entity values to `null`. Numeric order IDs become strings and numeric amount strings become numbers. Evaluation uses the original responses before these conversions.

## Evaluation

The Kaggle notebook loaded the original model from Hugging Face, measured the baseline before any training, and then reloaded the best saved adapter onto a fresh copy of the base model. Both runs used the same 200 test messages, system prompt and chat template. The model received only the customer message and extraction instructions. Decoding was greedy, with thinking disabled and a 128-token output limit.

| Model | Valid JSON | Valid schema | Field F1 | Exact match |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 100.00% | 100.00% | 54.93% | 1.50% |
| Qwen3-0.6B + LoRA | 100.00% | 97.50% | 92.77% | 70.00% |

Valid JSON measures the share of raw responses that parse. Valid schema also requires the six exact keys, allowed labels and value types. Exact match requires the complete object to match the reference, including nulls.

Micro field F1 equals twice the number of matching non-null field–value pairs divided by the number of predicted plus expected non-null pairs. A wrong value contributes both a false positive and a false negative. Matching nulls contribute neither. The adapter matched 866 populated fields out of 937 predicted and 930 expected, giving 2 × 866 / (937 + 930) = 92.77%.

To verify the table from the included raw responses without a model download, run

```bash
python evaluate.py results/base_raw.jsonl results/finetuned_raw.jsonl
```

To run a fresh comparison from the two Hugging Face repositories, use the same test file and keep the original responses with `--raw`.

```bash
python predict.py --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output base.jsonl --raw
python predict.py --model-dir harphool17/hinglish-complaints-qwen3-lora --input data/test.jsonl --output tuned.jsonl --raw
python evaluate.py --test data/test.jsonl base.jsonl tuned.jsonl
```

## Five test errors

The saved adapter made at least one error on 60 records. Field errors overlap across records. There were 33 sentiment errors, 22 intent errors, 14 product errors and 3 city errors. All five schema failures used an unsupported cancellation label, either `void` or `void_order`.

| Test ID | Expected | Predicted | Explanation |
|---|---|---|---|
| test-0001 | negative, soy chunks | positive, sach bolun | “Sach bolun” means “honestly”. The model treated that introductory phrase as a product and missed the negative cue “bahut kharab”. The refund concerns soy chunks. |
| test-0003 | missing_item | other | “Teen mangwaye” and “do hi hain” describe three ordered and two received. Identifying the shortfall requires comparing quantities even without the word “missing”. |
| test-0004 | product_name = null | ghar pahuncha | “Ghar pahuncha” describes reaching home. The customer says only “item”, leaving the product unnamed. |
| test-0011 | negative | positive | “Mood hi kharab” and “bekaar service” both express dissatisfaction. The model identified the damaged packet but reversed the sentiment. |
| test-0015 | refund_status | payment_issue | The customer asks about an overdue credit after returning besan. The words “credit” and “money” also occur in payment requests, but the completed return resolves the ambiguity. |

The [error log](results/finetuned_errors.json) includes the full messages, expected objects, raw generations and incorrect fields. The synthetic test set does not establish accuracy on real support traffic.

## Training and checkpoint selection

Open [the training notebook](section_b_kaggle.ipynb) in Kaggle, attach the three JSONL files from `data/`, enable Internet access and select a T4 GPU. Execute cells in order through step 5. The final publication cell is optional and disabled by default.

The run used one T4, FP16 mixed precision, seed 23 and AdamW with a learning rate of 0.0002. Each optimizer update accumulated four batches of four messages. Only answer tokens and the end token contributed to the training loss. LoRA used rank 16, alpha 32 and dropout 0.05 on the query, key, value, output, gate, up and down projections. The model had 10,092,544 trainable parameters.

| Epoch | Training loss | Validation loss | Optimizer steps |
|---|---:|---:|---:|
| 1 | 0.017197 | 0.039485 | 100 |
| 2 | 0.001277 | 0.032404 | 100 |

Epoch 2 had the lower validation loss. Both losses fell, though the gap grew. Unfamiliar wording remains a risk. The [run metadata](results/environment.json) records the base revision and original Kaggle environment, including its managed Python 3.13.16 runtime. The local submission targets Python 3.11.

![Training and validation cross-entropy by epoch](results/loss_curve.png)

## Attention tests

`scratch.py` implements scaled dot-product attention with causal and key-padding masks. A fully masked query returns zero. The six tests cover scaling, causal prefixes, unequal query and key lengths, different padding per batch, combined masks, gradients and half-precision stability. PyTorch's built-in attention serves as a reference in the tests.

## Dataset

Each line of the UTF-8 JSONL files contains an `id`, the customer message in `input` and the six expected fields in `output`.

| File | Rows | English | Hinglish | Rows per intent |
| --- | ---: | ---: | ---: | ---: |
| `data/train.jsonl` | 1,600 | 960 | 640 | 200 |
| `data/validation.jsonl` | 200 | 120 | 80 | 25 |
| `data/test.jsonl` | 200 | 120 | 80 | 25 |

The data is synthetic. I used AI assistance to draft 192 complaint patterns in English and Roman-script Hinglish. The generator uses a fixed random seed (20261212) to combine them with product names, cities, order references, prices, customer context and sentiment. It omits some details, including cases with all four optional fields missing. The resulting messages contain 30–69 whitespace-delimited words.

Each split uses distinct complaint patterns and expressions of sentiment. Some product and city names occur only in validation or only in test. The splits share short phrases for order details and contact preferences. Repeated sentence structures can make synthetic examples easier than real messages. Use validation for model selection and keep test examples out of training and prompt selection.

## Label conventions

- `intent` describes the main issue. For example, a failed debit is `payment_issue` and tracking an approved refund is `refund_status`.
- `sentiment` reflects the customer's expressed view. Explicit appreciation of support is positive, frustration is negative and factual requests are neutral. Each split has 20% positive, 40% negative and 40% neutral messages.
- `order_id` is a string including any prefix, suffix and internal hyphens. A leading # is a display marker.
- `product_name` is the named product requested. Generic words such as “item” provide no product name. `city` preserves the spelling of the place in the message.
- `amount_inr` is a number with currency markers and grouping commas removed. Unstated values are JSON `null`.

## Reproduce the data

Run from `section_b` with Python 3.11. The generator uses only the standard library.

```bash
python generate_data.py
```

The script checks message lengths, split sizes, intent counts, the language mix, unique identifiers, duplicate messages, entity mentions and numeric amounts. Existing files with different contents are protected. To generate a separate copy and a fresh review sample, use a new output directory and CSV filename.

```bash
python generate_data.py --output-dir regenerated --review regenerated_review.csv
```

## Manual review

The [100-row sample](review_100.csv) covers all eight intents, with 80 training, 10 validation and 10 test messages. It contains 60 English and 40 Hinglish examples. The CSV uses `hi` for Hinglish and displays absent values as `null`. AI-assisted inspection found no clear label mismatches under the conventions above. The human review is pending.

Read each message and compare all six labels with the text. Enter `OK` or `FIX` in `review_status` and record any corrections in `correction_notes`. Match corrections to the source rows by `id`. The review CSV is a worksheet. Editing it does not modify the JSONL files.
