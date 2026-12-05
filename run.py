"""One-pass Qwen3-8B baseline, converted from Qwen3_8B.ipynb.

Run from the repository root with a compatible CUDA GPU:
    python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl

Existing outputs are protected. Invalid responses remain in the logs and are
not converted into scientific verdicts or included in the valid JSONL.
"""

import argparse
import json
import re
import time
from importlib.metadata import version
from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-8B"


SYSTEM_PROMPT = """
You are a scientific claim verification assistant.

Verify the claim using only the provided paper.

Select the smallest sufficient set of evidence blocks.
Return at most 5 directly relevant block IDs.
Do not include unrelated blocks or repeat IDs.

Allowed verdicts:
- warranted: the evidence supports the claim.
- overclaimed: the evidence supports a weaker or narrower claim.
- contradicted: the evidence directly contradicts the claim.
- insufficient: there is not enough evidence.

Check numerical values, metrics, comparisons,
experimental conditions and limitations.

Do not invent evidence, numbers or block IDs.
Keep rationale_short within 60 words.

Return exactly one complete JSON object without Markdown.

Required fields:
- instance_id: string
- verdict: string
- confidence: number between 0 and 1
- predicted_eids: list of block IDs (maximum 5)
- issue_tags: list of strings
- rationale_short: string
"""


def make_system_prompt(schema):
    allowed_tags = schema["properties"]["issue_tags"]["items"]["enum"]
    suffix = (
        "\nAllowed issue_tags: "
        + json.dumps(allowed_tags)
        + "\nUse an empty list if no issue applies."
    )
    # The original run appended this instruction twice. Keep it unchanged
    # so the converted code reproduces the actual experimental prompt.
    return SYSTEM_PROMPT + suffix * 2


MAX_INPUT_TOKENS = 20000
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128

def tokenize_words(text):
    return re.findall(r"\w+", text.lower())

def count_tokens(text, tokenizer):
    return len(tokenizer.encode(text, add_special_tokens=False))

def prepare_context(paper, claim, tokenizer):
    from rank_bm25 import BM25Okapi

    blocks = paper["blocks"]

    full_text = "\n\n".join(
        f"[{b['bid']}]\n{b['text']}" for b in blocks
    )

    budget = MAX_INPUT_TOKENS - 1024

    if count_tokens(full_text, tokenizer) <= budget:
        return full_text, "full_text"

    chunks = []

    for block in blocks:
        tokens = tokenizer.encode(
            block["text"], add_special_tokens=False
        )

        for start in range(0, len(tokens), CHUNK_SIZE - CHUNK_OVERLAP):
            part = tokens[start:start + CHUNK_SIZE]
            text = tokenizer.decode(part)

            chunks.append(f"[{block['bid']}]\n{text}")

            if start + CHUNK_SIZE >= len(tokens):
                break

    bm25 = BM25Okapi([tokenize_words(c) for c in chunks])
    scores = bm25.get_scores(tokenize_words(claim))

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: scores[i],
        reverse=True
    )

    selected = []
    used_tokens = 0

    for i in ranked:
        size = count_tokens(chunks[i], tokenizer) + 4

        if used_tokens + size <= budget:
            selected.append(i)
            used_tokens += size

    context = "\n\n".join(chunks[i] for i in sorted(selected))

    return context, "bm25"


def load_model():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A compatible CUDA GPU is required for this baseline.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation="sdpa"
    )

    model.eval()
    return model, tokenizer


def baseline(item, model, tokenizer, system_prompt):
    import torch

    with open(item["article_path"], encoding="utf-8") as f:
        paper = json.load(f)

    claim = item["claim"]["text"]
    context, strategy = prepare_context(paper, claim, tokenizer)

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Instance ID: {item['instance_id']}\n"
                f"Claim: {claim}\n\n"
                f"Paper:\n{context}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    input_length = inputs.input_ids.shape[1]

    print("Instance:", item["instance_id"])
    print("Strategy:", strategy)
    print("Input tokens:", input_length)

    if input_length > MAX_INPUT_TOKENS:
        raise ValueError("Context budget exceeded")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False
        )

    response = tokenizer.decode(
        output[0][input_length:],
        skip_special_tokens=True
    ).strip()

    return response, context, strategy


def validate_prediction(result, item, schema):
    from jsonschema import validate

    validate(instance=result, schema=schema)

    with open(item["article_path"], encoding="utf-8") as f:
        paper = json.load(f)

    valid_ids = {b["bid"] for b in paper["blocks"]}

    if result["instance_id"] != item["instance_id"]:
        raise ValueError("Invalid instance_id")

    for eid in result["predicted_eids"]:
        if eid not in valid_ids:
            raise ValueError(f"Unknown evidence ID: {eid}")


def run_baseline(claims, model, tokenizer, schema, output_path, log_dir):
    import torch

    system_prompt = make_system_prompt(schema)
    config = {
        "model": MODEL_NAME,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "gpu": torch.cuda.get_device_name(0),
        "quantization": "4-bit NF4",
        "compute_dtype": "float16",
        "attention": "sdpa",
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": 1024,
        "thinking": False,
        "do_sample": False,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "versions": {name: version(name) for name in (
            "torch", "transformers", "accelerate", "bitsandbytes",
            "rank-bm25", "jsonschema", "tqdm"
        )},
    }
    (log_dir / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    from tqdm.auto import tqdm

    (log_dir / "system_prompt.txt").write_text(
        system_prompt, encoding="utf-8"
    )

    errors = []
    successful = 0

    with open(output_path, "x", encoding="utf-8") as f:
        for item in tqdm(claims):
            instance_id = item["instance_id"]
            start = time.time()

            try:
                response, context, strategy = baseline(item, model, tokenizer, system_prompt)

                (log_dir / f"{instance_id}_response.txt").write_text(
                    response, encoding="utf-8"
                )

                (log_dir / f"{instance_id}_context.txt").write_text(
                    context, encoding="utf-8"
                )

                metadata = {
                    "strategy": strategy,
                    "context_tokens": count_tokens(context, tokenizer),
                    "generation_tokens": count_tokens(response, tokenizer),
                    "runtime_seconds": time.time() - start
                }

                (log_dir / f"{instance_id}_metadata.json").write_text(
                    json.dumps(metadata, indent=2),
                    encoding="utf-8"
                )

                result = json.loads(response)
                validate_prediction(result, item, schema)

                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()

                successful += 1

            except Exception as e:
                errors.append({
                    "instance_id": instance_id,
                    "error": str(e)
                })

                print(f"Error {instance_id}: {e}")

    (log_dir / "errors.json").write_text(
        json.dumps(errors, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Successful: {successful}/{len(claims)}")
    print(f"Errors: {len(errors)}")


def main():
    parser = argparse.ArgumentParser(description="Scientific claim verification baseline")
    parser.add_argument("--method", choices=["baseline"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("schemas/prediction.schema.json"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs/baseline_repro"))
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new path.")
    if args.log_dir.exists() and any(args.log_dir.iterdir()):
        parser.error(f"Log directory is not empty: {args.log_dir}. Choose a new path.")

    with args.input.open(encoding="utf-8") as f:
        claims = [json.loads(line) for line in f if line.strip()]
    with args.schema.open(encoding="utf-8") as f:
        schema = json.load(f)

    # Input paths are relative to the repository root, just as in Colab.
    for item in claims:
        if not Path(item["article_path"]).is_file():
            parser.error(f"Paper not found: {item['article_path']}")

    print("Number of claims:", len(claims))
    model, tokenizer = load_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_baseline(claims, model, tokenizer, schema, args.output, args.log_dir)


if __name__ == "__main__":
    main()
