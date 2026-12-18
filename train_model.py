"""Local, supervised LoRA fine-tuning for CorpocrusherAI. No cloud training."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {
    "tiny": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "browser": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "desktop": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


def normalize(row):
    """Only accept conversational text, instruction/output or prompt/completion."""
    if not isinstance(row, dict):
        return None
    messages = row.get("messages")
    if messages is None:
        prompt = row.get("instruction", row.get("prompt"))
        answer = row.get("output", row.get("completion"))
        context = row.get("input", "")
        if not isinstance(prompt, str) or not isinstance(answer, str) or not isinstance(context, str):
            return None
        messages = [{"role": "user", "content": prompt + ("\n" + context if context else "")},
                    {"role": "assistant", "content": answer}]
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    clean = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return None
        role, content = msg.get("role"), msg.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content.strip():
            return None
        if role == "system" and i != 0:
            return None
        if role != "system":
            expected = "user" if not clean or clean[-1]["role"] in ("system", "assistant") else "assistant"
            if role != expected:
                return None
        clean.append({"role": role, "content": content.strip()})
    return clean if clean[-1]["role"] == "assistant" and clean[-2]["role"] == "user" else None


def prompt_key(messages):
    # Group all answers to the same prompt in one split, ignoring the system prompt.
    value = "\n".join(m["content"] for m in messages[:-1] if m["role"] == "user")
    norm = re.sub(r"\s+", " ", value.casefold()).strip()
    return hashlib.sha256(norm.encode()).hexdigest()


def split_examples(rows, seed, fraction=0.1):
    if not 0 < fraction < 1:
        raise ValueError("eval_fraction must be between 0 and 1")
    groups, observed = {}, set()
    for messages in rows:
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if key in observed:
            continue
        observed.add(key)
        groups.setdefault(prompt_key(messages), []).append(messages)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("At least two distinct valid prompts are required")
    n = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
    return ([m for k in keys[n:] for m in groups[k]],
            [m for k in keys[:n] for m in groups[k]])


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = normalize(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if row is None:
                raise ValueError(f"{path}:{line_no}: invalid conversation format")
            rows.append(row)
    return rows


def fetch_datasets(sources, seed):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    api = HfApi()
    rows, manifest = [], []
    for source in sources:
        repo = source["repo"]
        count = int(source["rows"])
        if not 0 < count <= 100000:
            raise ValueError(f"Invalid row limit for {repo}")
        info = api.dataset_info(repo, revision=source.get("revision"))
        revision = info.sha
        if not revision:
            raise ValueError(f"Cannot pin dataset revision: {repo}")
        # No dataset script execution. Use standard data formats on the Hub.
        data = load_dataset(repo, name=source.get("config"),
                            split=source.get("split", "train"), revision=revision,
                            streaming=True, trust_remote_code=False)
        sample = data.shuffle(seed=seed, buffer_size=min(1000, max(100, count)))
        accepted = 0
        for idx, row in enumerate(sample):
            if idx >= count * 10:
                break
            messages = normalize(row)
            if messages:
                rows.append(messages)
                accepted += 1
                if accepted >= count:
                    break
        if not accepted:
            raise ValueError(f"No usable examples from {repo}; check dataset shape")
        manifest.append({"repo": repo, "revision": revision, "config": source.get("config"),
                         "split": source.get("split", "train"), "accepted": accepted,
                         "declared_license": source.get("license", "Review dataset license")})
        print(f"{repo}: accepted {accepted} examples at {revision}")
    return rows, manifest


def encode(messages, tokenizer, max_length):
    """Mask everything before the last assistant response. Never train on prompts."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full.startswith(prompt):
        raise ValueError("Model chat template does not expose a matching assistant prefix")
    tokens = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokens["input_ids"]
    if len(ids) > max_length:
        return None
    labels = [token if offset[0] >= len(prompt) and offset[1] > offset[0] else -100
              for token, offset in zip(ids, tokens["offset_mapping"])]
    if not any(label != -100 for label in labels[1:]):
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def hardware(torch):
    print(f"PyTorch: {torch.__version__}; ROCm/HIP: {torch.version.hip}; CUDA: {torch.version.cuda}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {prop.name}, {prop.total_memory / (1024**3):.1f} GiB")
        # Execute a real GPU operation, not just check device enumeration.
        x = torch.ones(32, device="cuda")
        print(f"GPU operation: {x.sum().item()} (expected 32)")
        return True
    print("No PyTorch-compatible GPU detected.")
    return False


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train(args, cfg):
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    gpu = hardware(torch)
    if args.device == "cuda" and not gpu:
        raise RuntimeError("No working CUDA/HIP device. Follow the AMD setup guide first.")
    if args.device == "auto" and not gpu:
        raise RuntimeError("No working GPU; pass --device cpu intentionally for a tiny CPU run.")
    use_gpu = args.device != "cpu" and gpu
    if not use_gpu and args.profile == "desktop":
        raise ValueError("Use tiny/browser for CPU training, or configure your GPU.")
    seed = int(cfg["seed"])
    set_seed(seed)
    base = MODELS[args.profile]
    rev = HfApi().model_info(base, revision=cfg.get("base_revision")).sha
    if not rev:
        raise RuntimeError("Cannot pin base model revision")
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    # Download Hub rows only after the GPU check.
    local = read_jsonl(HERE / cfg["local_examples"])
    for local_path in args.local_data:
        local.extend(read_jsonl(local_path))
    sources = cfg["datasets"]
    if args.smoke:
        sources = [dict(s, rows=min(s["rows"], 48)) for s in sources[:1]]
    hub_rows, manifest = fetch_datasets(sources, seed) if not args.local_only else ([], [])
    a, b = split_examples(local + hub_rows, seed, cfg["eval_fraction"])
    tokenizer = AutoTokenizer.from_pretrained(base, revision=rev, use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for response masks")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    limit = min(cfg["max_length"], 384) if args.smoke else cfg["max_length"]
    def make_dataset(rows):
        records = [record for messages in rows if (record := encode(messages, tokenizer, limit)) is not None]
        if not records:
            raise ValueError("No examples fit the context limit. Increase max_length or edit the dataset.")
        return Dataset.from_list(records)
    training, validation = make_dataset(a), make_dataset(b)
    print(f"Usable examples: train={len(training)}, validation={len(validation)}")
    # Use fp32 parameters with mixed-precision autocast, avoiding bitsandbytes/CUDA-only quantization.
    model = AutoModelForCausalLM.from_pretrained(base, revision=rev, use_safetensors=True,
                                                trust_remote_code=False, attn_implementation="eager")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_rank"], lora_alpha=cfg["lora_rank"] * 2, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", bias="none"))
    model.print_trainable_parameters()
    def collate(batch):
        width = max(len(r["input_ids"]) for r in batch)
        return {k: torch.tensor([r[k] + [pad] * (width - len(r[k])) for r in batch], dtype=torch.long)
                for k, pad in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100))}
    opts = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=cfg["gradient_accumulation"],
        num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
        max_steps=3 if args.smoke else -1, logging_steps=1 if args.smoke else 10,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        fp16=use_gpu, use_cpu=not use_gpu, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        report_to=[], seed=seed, save_safetensors=True, dataloader_num_workers=0,
        remove_unused_columns=False, prediction_loss_only=True)
    trainer = Trainer(model=model, args=opts, train_dataset=training, eval_dataset=validation,
                      data_collator=collate, processing_class=tokenizer)
    write_json(out / "manifest.json", {"name": "CorpocrusherAI", "base_model": base, "base_revision": rev,
               "datasets": manifest, "config": cfg, "smoke": args.smoke,
               "train_examples": len(training), "eval_examples": len(validation)})
    result = trainer.train()
    scores = trainer.evaluate()
    write_json(out / "metrics.json", {"train": result.metrics, "eval": scores})
    trainer.save_model(str(out / "adapter"))
    tokenizer.save_pretrained(out / "adapter")
    # Keep adapter and merge on CPU for portable inference/export.
    model.to("cpu")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out / "merged", safe_serialization=True)
    tokenizer.save_pretrained(out / "merged")
    print(f"Done: {out / 'merged'}; evaluation: {scores}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=MODELS, default="desktop")
    p.add_argument("--config", type=Path, default=HERE / "training_config.json")
    p.add_argument("--output", default="training-output/desktop")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--hardware", action="store_true", help="Test installed PyTorch/GPU only")
    p.add_argument("--validate", action="store_true", help="Check local JSONL and split without ML dependencies")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--local-data", action="append", default=[], help="Additional reviewed JSONL file")
    p.add_argument("--smoke", action="store_true", help="Three optimization steps, not a finished model")
    args = p.parse_args()
    if args.hardware:
        import torch
        hardware(torch)
        return
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.validate:
        rows = read_jsonl(HERE / cfg["local_examples"])
        for path in args.local_data:
            rows.extend(read_jsonl(path))
        a, b = split_examples(rows, cfg["seed"], cfg["eval_fraction"])
        print(f"Validated local data: {len(a)} training and {len(b)} held-out examples")
        return
    train(args, cfg)


if __name__ == "__main__":
    main()
