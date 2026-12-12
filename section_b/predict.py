"""Extract order complaint fields from JSONL using Qwen3 or its LoRA adapter."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

INTENTS = (
    "late_delivery", "missing_item", "damaged_item", "wrong_item",
    "refund_status", "payment_issue", "cancel_order", "other",
)
SENTIMENTS = ("positive", "neutral", "negative")
SYSTEM = (
    "Extract the complaint in English or Hinglish. Reply with only one valid JSON object. "
    "Use these six keys in order: intent, sentiment, order_id, product_name, city, amount_inr. "
    "intent must be one of " + ", ".join(INTENTS) + ". "
    "sentiment is positive, neutral or negative. Explicit praise for help is positive, "
    "frustration is negative, and factual requests are neutral. Copy order_id as a string "
    "without a leading #. Use the requested product name and the city as written. "
    "Generic words like item are not product names. Convert rupees to a JSON number. "
    "Use JSON null for missing values. Never invent details. No markdown."
)


def normalize(raw):
    """Enforce the six-field prediction contract without using reference answers."""
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    intent = obj.get("intent")
    sentiment = obj.get("sentiment")
    result = {
        "intent": intent if intent in INTENTS else "other",
        "sentiment": sentiment if sentiment in SENTIMENTS else "neutral",
    }
    for key in ("order_id", "product_name", "city"):
        value = obj.get(key)
        if key == "order_id" and type(value) is int:
            value = str(value)
        result[key] = value.strip() if isinstance(value, str) and value.strip() else None
    amount = obj.get("amount_inr")
    if isinstance(amount, str):
        try:
            amount = float(amount.replace(",", "").strip())
        except ValueError:
            amount = None
    if type(amount) is int or (type(amount) is float and math.isfinite(amount)):
        result["amount_inr"] = amount
    else:
        result["amount_inr"] = None
    return result


def load_model(source, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Transformers detects adapter_config.json and loads the specified base via PEFT.
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@torch.inference_mode()
def generate_batch(model, tokenizer, messages):
    prompts = []
    for text in messages:
        chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        prompts.append(tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ))
    batch = tokenizer(
        prompts, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to(model.device)
    tokens = model.generate(
        **batch, do_sample=False, num_beams=1, max_new_tokens=128, use_cache=True,
        top_p=None, top_k=None, temperature=None, pad_token_id=tokenizer.pad_token_id,
    )
    generated = tokens[:, batch["input_ids"].shape[1]:]
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row["input"], str):
                    raise TypeError("input must be text")
                yield row["id"], row["input"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}, line {line_number}: {exc}") from exc


def predict(model_dir, source, destination, batch_size, raw_output=False):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose an output file different from the input.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    rows = list(read_rows(source))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if rows:
        model, tokenizer = load_model(model_dir, device)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Replace the destination only after every prediction has been written successfully.
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        pending = Path(work) / "predictions.jsonl"
        with pending.open("w", encoding="utf-8", newline="\n") as output:
            start = 0
            while start < len(rows):
                group = rows[start:start + batch_size]
                try:
                    answers = generate_batch(model, tokenizer, [text for _, text in group])
                except torch.cuda.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size //= 2
                    torch.cuda.empty_cache()
                    continue
                for (identifier, _), raw in zip(group, answers, strict=True):
                    if raw_output:
                        record = {"id": identifier, "raw": raw}
                    else:
                        record = {"id": identifier, "output": normalize(raw)}
                    output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                start += len(group)
        pending.replace(destination)
    print(f"Wrote {len(rows)} predictions to {destination}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Local model directory or Hugging Face ID")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16 if torch.cuda.is_available() else 2)
    parser.add_argument("--raw", action="store_true", help="Save raw generations for evaluate.py")
    args = parser.parse_args()
    predict(args.model_dir, args.input, args.output, args.batch_size, args.raw)


if __name__ == "__main__":
    main()
