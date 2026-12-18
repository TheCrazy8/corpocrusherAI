# Train CorpocrusherAI on your PC

CorpocrusherAI is an experimental general-purpose model for chat, writing,
coding, creativity, and productivity. This toolkit **adapts** existing SmolLM2 instruction models using LoRA rather than training from scratch. It supports raw-text continued pretraining followed by conversational fine-tuning.
It does not replace the current GitHub Pages application or its Supabase accounts.

## 1. Choose a profile

| Profile | Pretrained base | Intended use |
| --- | --- | --- |
| `tiny` | SmolLM2-135M-Instruct | Smoke tests and lightweight web deployment |
| `browser` | SmolLM2-360M-Instruct | More capable experimental browser model |
| `desktop` | SmolLM2-1.7B-Instruct | Default for Radeon RX 9070 XT with 16 GB VRAM; Python chat |

These are approximate starting points, not performance guarantees. The training
configuration is deliberately conservative (512-token sequence length, batch size
1, rank-8 LoRA, gradient accumulation, mixed precision). No CUDA-only
bitsandbytes or Unsloth dependency. The larger model may still run out of GPU or
system memory; start with the tiny smoke test. Allow tens of GB of free disk
space for libraries, base weights, temporary exports, and multiple checkpoints.

## 2. Windows 11 / RX 9070 XT installation

AMD lists the RX 9070 XT as compatible with PyTorch on Windows 11 in
its [Radeon compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html).
Install the driver required by the AMD release you choose and 64-bit Python 3.12.
Use the official [AMD PyTorch installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html)
for its ROCm 7.2.1 / PyTorch 2.9.1 wheel commands. If AMD has published a newer
compatible release, follow its instructions instead.
Do not install a generic CPU-only PyTorch build over AMD's GPU build.

In PowerShell, clone the repo and create an isolated environment:

```powershell
git clone https://github.com/TheCrazy8/corpocrusherAI.git
cd corpocrusherAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If you already cloned it, run `git pull` in that folder instead.
While the venv is active, run the two PowerShell installation blocks from
the AMD guide (ROCm SDK and PyTorch wheels). Then run:

```powershell
python -m pip install -r requirements-training.txt
python -m pip check
py train_model.py --hardware
py train_model.py --validate
python -m unittest -v test_training.py
```

PyTorch exposes ROCm through its `torch.cuda` API; seeing "CUDA available"
with an AMD Radeon and a nonempty HIP version is normal. The hardware command
also executes a real tensor operation. If the GPU is unavailable, stop and
check the driver, Python version, and installed wheels. If native Windows
training is unsupported for a specific operation, consult AMD's WSL/Linux
support before moving to that environment; CPU fallback is explicit only.

## 3. Build a first model

Run a 3-step tiny smoke test using only the bundled original data. This tests
downloads, tokenization, GPU training, validation and merging; it is not a
finished model.

```powershell
py train_model.py --profile tiny --smoke --local-only --output training-output/smoke
```

If successful, train the desktop model on local data plus a bounded sample
from Hugging Face:

```powershell
py train_model.py --profile desktop --output training-output/corpocrusher-desktop-v1
```

To build a different browser model, train a separate adapter on the smaller
base instead (adapters are **not interchangeable** across model sizes):

```powershell
py train_model.py --profile browser --output training-output/corpocrusher-browser-v1
```

If memory is tight, reduce `max_length` in a separate copy of
`training_config.json` and pass `--config my_config.json`. Reduce to tiny
if necessary. Use a new output folder for every attempt. The script does
not override an earlier run. If interrupted, unfinished checkpoints remain;
automatic resume is not implemented. The default output directory is relative
to your working directory.

## 4. Add Hugging Face and custom datasets

The bundled [smol-smoltalk dataset](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
is a compact chat instruction dataset. SmolLM2 already saw this dataset during
its original training; sampled rows serve as rehearsal, not novel knowledge
or an independent benchmark. The default configuration starts with 2,000 sampled Smol-SmolTalk rows, 2,000 UltraChat training rows, and 40 original assistant examples. Some rows will be discarded because of their length or format.

Edit a copy of `training_config.json` to add another reviewed dataset:

```json
{
  "repo": "HuggingFaceTB/smol-smoltalk",
  "split": "train",
  "rows": 1500,
  "license": "apache-2.0"
}
```

Add source objects to the `datasets` list. For multi-config datasets, add
`"config": "name-of-config"`. For reproducibility, use an optional commit
SHA in `"revision"`; the script records the resolved revision of each dataset
and base model. The `license` field is your declaration, not an automatic
license verification. Inspect dataset cards, rights, quality, and privacy
before selecting additional datasets. Streaming can still download substantial
data due to dataset shard size. No custom Hub code is allowed.

For your own examples, create `training-data/my_examples.jsonl` with one
conversation per line:

```jsonl
{"messages":[{"role":"user","content":"What is CorpocrusherAI?"},{"role":"assistant","content":"CorpocrusherAI is a general-purpose AI assistant."}]}
{"instruction":"Explain a Python list.","output":"A list is an ordered, mutable collection of values."}
```

Validate and then train:

```powershell
py train_model.py --validate --local-data training-data/my_examples.jsonl
py train_model.py --profile desktop --local-data training-data/my_examples.jsonl --output training-output/desktop-v2
```

The trainer accepts text chat messages, instruction/output, or prompt/completion
rows. It groups identical prompts before splitting, removes duplicate conversations,
masks conversation context from the loss, and rejects examples exceeding the
configured sequence length. Only the final assistant turn contributes to loss.
Dataset sources that use another format need a mapping or converter first.

Never paste passwords, keys, private account records, or someone else's personal
conversations into training examples. The app's Supabase chats are **not**
automatically downloaded or trained on. The generated models may memorize data.
For evaluation, keep new prompts outside the training set.

### Raw documents and Wikipedia (training toolkit v2)

Use the bundled `training_config_wikipedia.json` for a two-stage run. It
intentionally samples 1,000 English Wikipedia documents from the November 2023
dump, rather than attempting the entire collection. The default chat-only config
still works. Start with a tiny two-stage hardware smoke test:

```powershell
git pull
py train_model.py --config training_config_wikipedia.json --validate
py train_model.py --profile tiny --config training_config_wikipedia.json --smoke --output training-output/wiki-smoke
```

After successful testing, train the desktop profile (new output folder):

```powershell
py train_model.py --profile desktop --config training_config_wikipedia.json --output training-output/corpocrusher-wiki-v1
```

The example source object is:

```json
{
  "repo": "wikimedia/wikipedia",
  "config": "20231101.en",
  "split": "train",
  "format": "text",
  "text_field": "text",
  "rows": 1000,
  "license": "cc-by-sa-3.0 / gfdl (review dataset terms)"
}
```

The Hub config and split are separate. The trainer also accepts an old pasted
`"split": "20231101.en/train"` when config is omitted; it normalizes this into
two fields. `rows` is a per-source upper bound (1–100,000). Whole-dataset
training is not recommended on a 16 GB GPU. Streaming still uses bandwidth and
may cache or read large shards.

Use `"format": "chat"` for conversational examples, `"format": "text"` for raw
documents, or omit it for auto-detection. Use `text_field` for a nonstandard text
column. Raw documents are cut to a configurable character budget, deduplicated
and split into training/evaluation by exact normalized document text **before**
tokenization. Up to `max_text_chunks_per_document` token blocks of
`max_length` tokens are used from each document. No fake question/answer pairs
are manufactured from Wikipedia. The raw stage predicts next tokens in the text;
the chat stage only predicts the final assistant answer. Different articles
may still contain similar content; the held-out loss is not a factual benchmark.

Default limits: 24,000 characters per document, 25,000,000 raw characters total,
four chunks per document, 512 tokens per chunk. These are conservative workload
bounds, not guaranteed VRAM estimates. Select a smaller sample before raising
limits. Each active stage uses an independent optimizer and separate checkpoint
directory; both update the same adapter in order. `metrics.json` records each
stage separately. The final adapter and merged model include both stages.

Optional stage selectors:
- `--stage auto` (default): raw text first when present, then chat.
- `--stage text`: only document continued pretraining.
- `--stage chat`: only chat fine-tuning; explicitly text sources are skipped.

To use private local read-only files, add `--local-text` for each reviewed TXT,
Markdown, or JSONL file. JSONL needs plain text in a `text` field (optional
`title`). At least two distinct nonempty documents are required for a document
split. A TXT/Markdown file counts as one document. No file data is automatically
uploaded; the trainer only downloads configured Hub sources.

```powershell
py train_model.py --profile tiny --smoke --local-only --local-text training-data/article1.txt --local-text training-data/article2.txt --output training-output/local-text-smoke
```

**Publication and attribution:** The Wikimedia dataset card lists CC BY-SA 3.0
and GFDL. Review its terms, individual article rights, and attribution before
redistributing weights or data; the toolkit does not determine legal
compatibility. The trainer preserves sampled public article URL, title, source
revision, license declaration, and split in `document_sources.jsonl`, without
storing article bodies in the manifest. Export includes that metadata and avoids
automatically labeling a mixed-source model Apache-2.0. Keep private files out
of a public model unless you have permission and have assessed memorization risk.

Raw training can improve familiarity with text patterns, but it does not turn
a small model into a reliable encyclopedia or provide live information. Retrieval
with source links is a separate feature and is often preferable for factual queries.

### UltraTerminal: reviewed agent-task examples

[UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal) is
a reinforcement-learning task inventory, not a chat response dataset. Each task
describes a problem, but its reference solution and grader are separate files.
It does not become useful supervised training data just by training on the
instruction field.

The new `training_task_sources.json` registry lists UltraTerminal as review-required.
Its metadata importer samples up to eight `coding_additions` tasks and 22
nine-point-reviewed `knowledge_work` tasks. It excludes the quarantined and
held-out rows, other task pools, cyber and hard splits. Individual licenses
vary and a pending admissibility flag does not mean approved for training.
No bundle, executable, solution, container or hidden grader is downloaded or run;
the importer only reads the public metadata inventory.

```powershell
py prepare_task_data.py
```

Open the generated `training-data/ultraterminal_review.jsonl` in a text editor.
For each task you choose, independently check its source rights and suitability,
write a concise self-contained `reviewed_prompt` and a correct, original
`reviewed_answer`, and mark `license_reviewed` and
`approved_for_training` true only after review. Avoid confidential input,
tasks requiring external actions, cyber tasks, and answers that pretend to have
performed missing operations. The original task instruction is never
automatically used as a training completion. If needed, rewrite the prompt
to fit the trainer's 512-token context. Leave `original_instruction` and
`source` untouched.

```powershell
py prepare_task_data.py --validate-review training-data/ultraterminal_review.jsonl
py train_model.py --validate --task-review training-data/ultraterminal_review.jsonl
py train_model.py --profile desktop --config training_config_wikipedia.json --task-review training-data/ultraterminal_review.jsonl --output training-output/corpocrusher-tasks-v1
```

Only approved examples are added to the chat stage. The training run records
public task provenance in `reviewed_task_sources.json`, copied into a browser
export for attribution review. Keep your review files in the ignored
`training-data/` directory. These checks validate the local metadata format and
flags; they do not independently verify your answer, copyright rights, or the
truth of a hand-edited source record. The default chat and Wikipedia configs
remain runnable without task-review data. True interactive agent reinforcement
learning with container isolation and reward verification is not implemented.

## 5. Test the results

```powershell
python chat_model.py --base desktop
python chat_model.py --model training-output/corpocrusher-desktop-v1/merged
```

Test the same previously unseen prompts on both models. Check accuracy, code
correctness, tone, and whether the model makes unsupported claims.
The `metrics.json` file records loss on the held-out sample; it does not establish
general-purpose quality, safety, or improvements over the original.
A 1.7B model is useful for experimentation but will not match large hosted assistants.

A run writes:
- `adapter/`: small trainable LoRA weights and tokenizer
- `merged/`: complete local SafeTensors model and tokenizer
- `checkpoints/`: separate intermediate checkpoints for each training stage
- `manifest.json`, `metrics.json`: settings, resolved revisions and per-stage metrics

## 6. Deploy a browser version

The website's model library currently expects compatible **ONNX** decoder
weights, not Python or a raw LoRA adapter. Install the export dependencies
after training:

```powershell
python -m pip install -r requirements-export.txt
python -m pip check
python export_model.py training-output/corpocrusher-browser-v1 --output model-output/corpocrusher-browser-v1
```

The exporter supports tiny and browser profiles, creates
`onnx/model_quantized.onnx` and tokenizer/config files, and checks ONNX
structure plus CPU execution-session loading. This isn't a browser generation
test. The desktop profile is deliberately excluded to reduce huge export
memory requirements. Windows ROCm training and ONNX export still need testing
on your machine. If export dependencies conflict, create a separate CPU PyTorch
environment for ONNX export, installing the pinned Transformers and Optimum
dependencies there.

When you have reviewed the model, its output, data licenses and the manifest,
you may publish it yourself to a Hugging Face model repository. Create a model
repo from the [Hub web interface](https://huggingface.co/new) first; keep it
private while testing. A write token is required for the following upload.
The installed older Hub CLI is `huggingface-cli`:

```powershell
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/CorpocrusherAI-browser-v1 model-output/corpocrusher-browser-v1 --repo-type model
```

Do not commit the token or paste it into this website. A private repo cannot
currently load in the Pages model library. Only make it public once you have
reviewed the data and are comfortable publishing the weights. Retain base and
dataset attribution and the Apache 2.0 license/notice from the original model.
Review the generated model card rather than treating it as a full license audit.

For a public compatible model, open
[Models & datasets](https://thecrazy8.github.io/corpocrusherAI/library.html),
paste its model ID, select `q8` and CPU/WASM, and click **Download & test**.
If successful, save the model to your account. If generation fails, keep
the working default model and inspect the browser export/operator error.
GitHub Pages hosts only the interface; GPU training happens on your own PC.
The model is downloaded to the browser, while the model preset and account
data stay in Supabase. No hosted GPU or paid API is required.

## Status

Source code and dependency-free tests are included. No model training, downloads,
GPU training, ONNX conversion or deployment of newly trained weights were executed
in the development environment. The first end-to-end hardware smoke test must
run on your PC.
