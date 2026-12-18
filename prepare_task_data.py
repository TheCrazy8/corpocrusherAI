"""Prepare a local human-review queue for task-inventory datasets, never execute tasks."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "harness-hub/UltraTerminal"
ALLOWED = {"coding": "coding_additions", "knowledge_work": "knowledge_work"}
MAX_PROMPT_CHARS = 3000
MAX_ANSWER_CHARS = 5000


def candidate(row, split, revision):
    """Select only narrow reviewed pools; do not include denied or held-out examples."""
    if split not in ALLOWED or row.get("pool") != ALLOWED[split]:
        return None
    # Pending training-admissibility is review-only, never automatic training.
    if row.get("training_admissible") is False or row.get("usage") not in (None, ""):
        return None
    if split == "knowledge_work" and row.get("nine_point_qualified") is not True:
        return None
    task_id, instruction, license = (row.get(k) for k in ("task_id", "instruction", "source_license"))
    if not all(isinstance(x, str) and x.strip() for x in (task_id, instruction, license)):
        return None
    if len(instruction) > 30000:
        return None
    return {
        "source": {"repo": REPO, "revision": revision, "split": split, "pool": row["pool"],
                   "task_id": task_id, "source_license": license,
                   "training_admissible": row.get("training_admissible"),
                   "usage": row.get("usage"), "nine_point_qualified": row.get("nine_point_qualified"),
                   "task_url": row.get("task_url"), "task_revision": row.get("task_revision"),
                   "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest()},
        "original_instruction": instruction,
        "reviewed_prompt": "",
        "reviewed_answer": "",
        "license_reviewed": False,
        "approved_for_training": False,
    }


def fetch_queue(output, config, seed):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    source = json.loads(config.read_text(encoding="utf-8"))["sources"][0]
    if source["repo"] != REPO or source["config"] != "default":
        raise ValueError("This importer only supports UltraTerminal's validated metadata schema")
    revision = HfApi().dataset_info(REPO, revision=source.get("revision")).sha
    if not revision:
        raise RuntimeError("Unable to resolve source revision")
    queue, seen = [], set()
    for settings in source["splits"]:
        split = settings["split"]
        if ALLOWED.get(split) != settings["pool"]:
            raise ValueError("Unsupported pool; this importer excludes cyber, hard and unreviewed tasks")
        limit = settings["rows"]
        if not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("rows must be 1–200 per task pool")
        data = load_dataset(REPO, "default", split=split, revision=revision,
                            streaming=True, trust_remote_code=False)
        count = 0
        for row in data.shuffle(seed=seed, buffer_size=1000):
            item = candidate(row, split, revision)
            if item and item["source"]["task_id"] not in seen:
                seen.add(item["source"]["task_id"])
                queue.append(item)
                count += 1
                if count == limit:
                    break
        print(f"{split}: {count} review candidates (not training examples)")
    if not queue:
        raise RuntimeError("No eligible task metadata found; check the dataset schema")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for item in queue:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Review file saved: {output}. No solutions or task scripts were downloaded or executed.")


def read_approved(path):
    """Return human-approved instruction/output rows plus public source metadata."""
    examples, provenance, seen = [], [], set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            if entry.get("approved_for_training") is not True:
                continue
            source = entry.get("source")
            if not isinstance(source, dict) or source.get("repo") != REPO:
                raise ValueError(f"{path}:{line_number}: unrecognized task source")
            split = source.get("split")
            if (split not in ALLOWED or source.get("pool") != ALLOWED[split]
                    or source.get("training_admissible") is False
                    or source.get("usage") not in (None, "")
                    or (split == "knowledge_work" and source.get("nine_point_qualified") is not True)):
                raise ValueError(f"{path}:{line_number}: excluded task pool or usage")
            if entry.get("license_reviewed") is not True:
                raise ValueError(f"{path}:{line_number}: review the individual source license first")
            for key in ("source_license", "task_id", "revision", "instruction_sha256"):
                if not isinstance(source.get(key), str) or not source[key].strip():
                    raise ValueError(f"{path}:{line_number}: missing {key}")
            original = entry.get("original_instruction")
            if not isinstance(original, str) or hashlib.sha256(original.encode()).hexdigest() != source["instruction_sha256"]:
                raise ValueError(f"{path}:{line_number}: original instruction integrity check failed")
            prompt, answer = entry.get("reviewed_prompt"), entry.get("reviewed_answer")
            if (not isinstance(prompt, str) or not isinstance(answer, str) or not prompt.strip()
                    or not answer.strip() or len(prompt) > MAX_PROMPT_CHARS or len(answer) > MAX_ANSWER_CHARS):
                raise ValueError(f"{path}:{line_number}: write a concise, self-contained prompt and verified answer")
            key = (source["repo"], source["task_id"])
            if key in seen:
                raise ValueError(f"{path}:{line_number}: duplicate approved task ID")
            seen.add(key)
            examples.append({"instruction": prompt.strip(), "output": answer.strip()})
            public = {k: source[k] for k in ("repo", "revision", "split", "pool", "task_id",
                       "source_license", "task_url", "task_revision", "instruction_sha256") if k in source}
            provenance.append(public)
    return examples, provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "training_task_sources.json")
    p.add_argument("--output", type=Path, default=Path("training-data/ultraterminal_review.jsonl"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validate-review", type=Path, help="Count approved examples; do not download anything")
    args = p.parse_args()
    if args.validate_review:
        examples, _ = read_approved(args.validate_review)
        print(f"{len(examples)} approved training examples")
        return
    if args.output.exists():
        raise FileExistsError(f"Choose a new review file: {args.output}")
    fetch_queue(args.output, args.config, args.seed)


if __name__ == "__main__":
    main()
