"""Local document continued pretraining and chat LoRA fine-tuning for CorpocrusherAI."""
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


def source_settings(source):
    """Normalize explicit source settings and reject excessive workloads early."""
    source = dict(source)
    if not isinstance(source.get("repo"), str) or not source["repo"].strip():
        raise ValueError("Each dataset needs a Hugging Face repo ID")
    try:
        count = int(source["rows"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source['repo']}: rows must be a whole number") from exc
    if isinstance(source["rows"], (float, bool)) or not 1 <= count <= 100000:
        raise ValueError(f"{source['repo']}: rows must be between 1 and 100000. Start with a small sample.")
    source["rows"] = count
    source.setdefault("format", "auto")
    if source["format"] not in ("auto", "chat", "text"):
        raise ValueError(f"{source['repo']}: format must be auto, chat or text")
    source.setdefault("split", "train")
    # Accept the commonly pasted config/split form too.
    if "/" in source["split"] and not source.get("config"):
        source["config"], source["split"] = source["split"].rsplit("/", 1)
    return source


def normalize_document(row, max_chars=24000, text_field="text"):
    """Extract bounded plain text and optional public attribution fields."""
    if isinstance(row, str):
        row = {"text": row}
    if not isinstance(row, dict):
        return None
    body = row.get(text_field)
    if not isinstance(body, str) or not body.strip():
        return None
    title = row.get("title")
    title = title.strip()[:300] if isinstance(title, str) else ""
    body = body.strip()
    # Bound tokenization cost, but never add raw document text to the manifest.
    text = ((title + "\n\n") if title else "") + body
    result = {"text": text[:max_chars], "truncated": len(text) > max_chars}
    for field in ("id", "url", "title"):
        value = row.get(field)
        if isinstance(value, (str, int)):
            result[field] = str(value)[:2000]
    return result


def classify(row, source, max_chars):
    """Return (chat|text, normalized row). Chat takes priority in auto mode."""
    if source["format"] != "text":
        messages = normalize(row)
        if messages:
            return "chat", messages
    if source["format"] != "chat":
        # Don't silently reinterpret malformed conversational data as raw text.
        if source["format"] == "auto" and isinstance(row, dict) and any(
                k in row for k in ("messages", "instruction", "prompt")):
            return None
        document = normalize_document(row, max_chars, source.get("text_field", "text"))
        if document:
            return "text", document
    return None


def document_key(document):
    return hashlib.sha256(re.sub(r"\s+", " ", document["text"].casefold()).strip().encode()).hexdigest()


def split_documents(documents, seed, fraction):
    """Split by document before chunking; exact duplicate texts never cross splits."""
    if not 0 < fraction < 1:
        raise ValueError("eval_fraction must be between 0 and 1")
    unique = {}
    for doc in documents:
        unique.setdefault(document_key(doc), doc)
    keys = sorted(unique)
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("At least two different documents are required for raw-text training")
    count = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
    return [unique[k] for k in keys[count:]], [unique[k] for k in keys[:count]]


def encode_document(doc, tokenizer, max_length, max_chunks):
    """Independent token blocks for causal next-token prediction, without chat prompts."""
    ids = tokenizer(doc["text"], add_special_tokens=False)["input_ids"]
    if not doc.get("truncated") and tokenizer.eos_token_id is not None:
        ids = ids + [tokenizer.eos_token_id]
    ids = ids[:max_length * max_chunks]
    result = []
    for i in range(0, len(ids), max_length):
        block = ids[i:i + max_length]
        if len(block) >= 2:
            result.append({"input_ids": block, "attention_mask": [1] * len(block),
                           "labels": [-100] + block[1:]})
    return result


def read_local_text(path, max_chars):
    path = Path(path)
    if path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError(f"{path.name}: local document file exceeds 20 MiB")
    if path.suffix.lower() == ".jsonl":
        docs = []
        with path.open(encoding="utf-8") as handle:
            for n, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                doc = normalize_document(json.loads(line), max_chars)
                if not doc:
                    raise ValueError(f"{path.name}:{n}: expected a text field")
                docs.append(doc)
                if len(docs) > 100000:
                    raise ValueError("Too many local documents; use a smaller sample")
        return docs
    if path.suffix.lower() not in (".txt", ".md"):
        raise ValueError("Local text inputs must be .txt, .md or text-field .jsonl")
    doc = normalize_document(path.read_text(encoding="utf-8"), max_chars)
    return [doc] if doc else []


def fetch_datasets(sources, seed, max_chars, max_total_chars, stage, smoke=False):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    api = HfApi()
    chats, documents, manifest = [], [], []
    total_chars = 0
    for source in sources:
        source = source_settings(source)
        if stage != "auto" and source["format"] not in ("auto", stage):
            continue
        repo = source["repo"]
        count = min(source["rows"], 24) if smoke else source["rows"]
        info = api.dataset_info(repo, revision=source.get("revision"))
        revision = info.sha
        if not revision:
            raise ValueError(f"Cannot pin dataset revision: {repo}")
        data = load_dataset(repo, name=source.get("config"), split=source["split"], revision=revision,
                            streaming=True, trust_remote_code=False)
        sample = data.shuffle(seed=seed, buffer_size=min(1000, max(100, count)))
        counts = {"chat": 0, "text": 0}
        for idx, row in enumerate(sample):
            if idx >= count * 10:
                break
            item = classify(row, source, max_chars)
            if not item:
                continue
            kind, record = item
            if stage != "auto" and kind != stage:
                continue
            if kind == "chat":
                chats.append(record)
            else:
                total_chars += len(record["text"])
                if total_chars > max_total_chars:
                    raise ValueError("Raw document character budget exceeded. Reduce rows or max_document_chars, "
                                     "or deliberately raise max_text_total_chars.")
                record["source"] = {"repo": repo, "config": source.get("config"), "revision": revision,
                                    "license": source.get("license", "Review source license")}
                documents.append(record)
            counts[kind] += 1
            if sum(counts.values()) >= count:
                break
        if not sum(counts.values()):
            if stage != "auto" and source["format"] == "auto":
                print(f"{repo}: no {stage} rows; skipped")
                continue
            raise ValueError(f"No usable examples from {repo}; check format, split and text_field")
        manifest.append({"repo": repo, "revision": revision, "config": source.get("config"),
                         "split": source["split"], "requested": count, "accepted": counts,
                         "format": source["format"], "declared_license": source.get("license", "Review dataset license")})
        print(f"{repo}: accepted {counts} at {revision}")
    return chats, documents, manifest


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
    max_chars = int(cfg.get("max_document_chars", 24000))
    max_total_chars = int(cfg.get("max_text_total_chars", 25000000))
    max_chunks = int(cfg.get("max_text_chunks_per_document", 4))
    if max_chars < 100 or max_total_chars < max_chars or not 1 <= max_chunks <= 128:
        raise ValueError("Invalid document budgets")
    local = []
    task_provenance = []
    if args.stage != "text":
        local = read_jsonl(HERE / cfg["local_examples"])
        for local_path in args.local_data:
            local.extend(read_jsonl(local_path))
        if args.task_review:
            from prepare_task_data import read_approved
            seen_tasks = set()
            for path in args.task_review:
                examples, provenance = read_approved(path)
                for example, source in zip(examples, provenance):
                    key = (source["repo"], source["task_id"])
                    if key in seen_tasks:
                        raise ValueError("Duplicate approved task across review files")
                    seen_tasks.add(key)
                    local.append(normalize(example))
                    task_provenance.append(source)
            if not task_provenance:
                raise ValueError("No approved task examples. Fill the review file before training.")
            print(f"Approved reviewed task examples: {len(task_provenance)}")
    documents = []
    if args.stage != "chat":
        for local_path in args.local_text:
            documents.extend(read_local_text(local_path, max_chars))
    local_chars = sum(len(doc["text"]) for doc in documents)
    if local_chars > max_total_chars:
        raise ValueError("Local documents exceed the configured raw character budget")
    sources = cfg["datasets"]
    hub_rows, hub_documents, manifest = fetch_datasets(
        sources, seed, max_chars, max_total_chars - local_chars,
        args.stage, args.smoke) if not args.local_only else ([], [], [])
    documents.extend(hub_documents)
    tokenizer = AutoTokenizer.from_pretrained(base, revision=rev, use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for response masks")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    limit = min(cfg["max_length"], 384) if args.smoke else cfg["max_length"]
    if limit < 8:
        raise ValueError("max_length must be at least 8")
    stages = {}
    if documents and args.stage != "chat":
        a, b = split_documents(documents, seed, cfg["eval_fraction"])
        def make_text_dataset(rows):
            records = [record for doc in rows for record in encode_document(doc, tokenizer, limit, max_chunks)]
            if not records:
                raise ValueError("No usable raw text blocks in one split")
            return Dataset.from_list(records)
        stages["text"] = (make_text_dataset(a), make_text_dataset(b))
        # Public source metadata only. Retain attribution and split without raw article bodies.
        with (out / "document_sources.jsonl").open("w", encoding="utf-8") as handle:
            for split, rows in (("train", a), ("eval", b)):
                for doc in rows:
                    if "source" in doc:
                        record = {k: doc[k] for k in ("source", "id", "url", "title") if k in doc}
                        record.update({"split": split, "document_sha256": document_key(doc)})
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if (local or hub_rows) and args.stage != "text":
        a, b = split_examples(local + hub_rows, seed, cfg["eval_fraction"])
        def make_chat_dataset(rows):
            records = [record for messages in rows if (record := encode(messages, tokenizer, limit)) is not None]
            if not records:
                raise ValueError("No chat examples fit the context limit. Increase max_length or edit the dataset.")
            return Dataset.from_list(records)
        stages["chat"] = (make_chat_dataset(a), make_chat_dataset(b))
    if not stages:
        raise ValueError("No data for selected stage. Configure appropriate datasets or local files.")
    for name, (training, validation) in stages.items():
        print(f"{name}: train={len(training)}, eval={len(validation)}")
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
    stage_info = {name: {"train_examples": len(data[0]), "eval_examples": len(data[1])}
                  for name, data in stages.items()}
    write_json(out / "manifest.json", {"name": "CorpocrusherAI", "base_model": base, "base_revision": rev,
               "datasets": manifest, "config": cfg, "smoke": args.smoke, "stages": stage_info,
               "local_chat_examples": len(local), "local_text_documents": len(documents) - len(hub_documents),
               "reviewed_task_examples": len(task_provenance),
               "publication_review_required": bool(documents or args.local_data or args.local_text or task_provenance)})
    if task_provenance:
        write_json(out / "reviewed_task_sources.json", task_provenance)
    metrics = {}
    scores = {}
    # The same LoRA adapter is updated first on raw text, then on supervised chat.
    # Each stage uses its own optimizer and evaluation loss; no merging between stages.
    for name, (training, validation) in stages.items():
        print(f"Beginning {name} stage")
        opts = TrainingArguments(
            output_dir=str(out / "checkpoints" / name), per_device_train_batch_size=1,
            per_device_eval_batch_size=1, gradient_accumulation_steps=cfg["gradient_accumulation"],
            num_train_epochs=cfg.get("text_epochs", 1) if name == "text" else cfg["epochs"],
            learning_rate=cfg.get("text_learning_rate", 0.00005) if name == "text" else cfg["learning_rate"],
            max_steps=3 if args.smoke else -1, logging_steps=1 if args.smoke else 10,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            fp16=use_gpu, use_cpu=not use_gpu, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
            report_to=[], seed=seed, save_safetensors=True, dataloader_num_workers=0,
            remove_unused_columns=False, prediction_loss_only=True)
        trainer = Trainer(model=model, args=opts, train_dataset=training, eval_dataset=validation,
                          data_collator=collate, processing_class=tokenizer)
        result = trainer.train()
        scores = trainer.evaluate()
        metrics[name] = {"train": result.metrics, "eval": scores}
        write_json(out / "metrics.json", metrics)
        trainer.save_model(str(out / "adapter"))
        tokenizer.save_pretrained(out / "adapter")
        del trainer
        if use_gpu:
            torch.cuda.empty_cache()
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
    p.add_argument("--task-review", action="append", default=[], help="Human-approved task-review JSONL")
    p.add_argument("--local-text", action="append", default=[], help="Reviewed TXT/MD/text JSONL document file")
    p.add_argument("--stage", choices=("auto", "chat", "text"), default="auto",
                   help="auto: raw text stage then chat stage, when data is available")
    p.add_argument("--smoke", action="store_true", help="Three optimization steps per active stage")
    args = p.parse_args()
    if args.hardware:
        import torch
        hardware(torch)
        return
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.validate:
        for source in cfg["datasets"]:
            source_settings(source)
        print(f"Validated {len(cfg['datasets'])} Hub source settings (no network requests).")
        if args.stage != "text":
            rows = read_jsonl(HERE / cfg["local_examples"])
            for path in args.local_data:
                rows.extend(read_jsonl(path))
            if args.task_review:
                from prepare_task_data import read_approved
                seen = set()
                for path in args.task_review:
                    approved, provenance = read_approved(path)
                    for example, source in zip(approved, provenance):
                        key = (source["repo"], source["task_id"])
                        if key in seen:
                            raise ValueError("Duplicate approved task across review files")
                        seen.add(key)
                        rows.append(normalize(example))
                if not seen:
                    raise ValueError("No approved task examples. Fill the review file before training.")
                print(f"Validated {len(seen)} approved task examples")
            a, b = split_examples(rows, cfg["seed"], cfg["eval_fraction"])
            print(f"Validated local chats: {len(a)} training and {len(b)} held-out examples")
        if args.stage != "chat" and args.local_text:
            docs = [d for path in args.local_text for d in read_local_text(path, cfg.get("max_document_chars", 24000))]
            a, b = split_documents(docs, cfg["seed"], cfg["eval_fraction"])
            print(f"Validated local documents: {len(a)} training and {len(b)} held-out documents")
        return
    train(args, cfg)


if __name__ == "__main__":
    main()
