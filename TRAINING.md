# Train CorpocrusherAI on your PC

CorpocrusherAI is an experimental general-purpose model for chat, writing,
coding, creativity, and productivity. This toolkit **fine-tunes** existing
SmolLM2 instruction models using LoRA rather than training from scratch.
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
python train_model.py --hardware
python train_model.py --validate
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
python train_model.py --profile tiny --smoke --local-only --output training-output/smoke
```

If successful, train the desktop model on local data plus a bounded sample
from Hugging Face:

```powershell
python train_model.py --profile desktop --output training-output/corpocrusher-desktop-v1
```

To build a different browser model, train a separate adapter on the smaller
base instead (adapters are **not interchangeable** across model sizes):

```powershell
python train_model.py --profile browser --output training-output/corpocrusher-browser-v1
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
or an independent benchmark. The toolkit starts with 1,500 sampled rows and
40 original assistant examples.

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
python train_model.py --validate --local-data training-data/my_examples.jsonl
python train_model.py --profile desktop --local-data training-data/my_examples.jsonl --output training-output/desktop-v2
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
- `checkpoints/`: intermediate training checkpoints
- `manifest.json`, `metrics.json`: settings, resolved revisions and metrics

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
