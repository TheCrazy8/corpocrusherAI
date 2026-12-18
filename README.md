# ModularAI — v0.3.0

A hybrid AI workspace with browser-local model inference and an optional Python server. **ModularAI is a provisional name.**
A static website is served from GitHub Pages; Python runs on separate cloud,
self-hosted or local infrastructure. Supabase handles authentication and cloud
conversations.

## Train your own CorpocrusherAI model

[Training guide](TRAINING.md): fine-tune a SmolLM2 model locally with
Hugging Face datasets, raw documents, and your own JSONL examples. The v2 trainer supports a raw-text stage (including a bounded Wikipedia sample), followed by chat fine-tuning, with document-level validation splits and source attribution. Includes a Windows 11 AMD Radeon setup guide, local comparison chat, and an ONNX exporter for small browser-compatible profiles. New weights require training
and testing on your PC; the existing hosted app is unchanged.

Agent-task datasets are tracked in `training_task_sources.json`. UltraTerminal has an explicit human-review-to-chat-training workflow via `prepare_task_data.py` and `--task-review`; the app does not execute task bundles. See the training guide for details.

## Model and dataset library (v0.3)

Open [Models & datasets](https://thecrazy8.github.io/corpocrusherAI/library.html).
Search public Hugging Face models or paste any public model ID, browse its files,
and download individual weights (ONNX, GGUF, SafeTensors, etc.) directly from
Hugging Face. Only compatible instruction/chat ONNX models with a supported
Transformers.js text-generation architecture can run in browser chat. Choose a
weight format and CPU/WASM or WebGPU; use **Download & test** before saving.
The model revision is pinned where the Hub returns a commit SHA. Model weights
are cached on the device, not uploaded to Supabase. Large models can exceed RAM,
GPU limits or storage quotas. Private/gated models require access on Hugging Face
and are not loaded by the app. No remote code is executed from model repos.

Sign in to save up to 32 model presets per account. Return to chat, select the
Browser AI backend, choose the preset, and use **Load model** or send a message.

Search public Hugging Face datasets or paste a dataset ID; select a config,
split, offset and up to 100 rows, then select the text columns for import. Or use
a TXT/Markdown/CSV/JSON/JSONL file up to 1 MB. CSV is imported as plain text
lines, not as a complex spreadsheet. Review the preview before saving.
A dataset stores at most 100 text chunks and approximately 88 KB of text per
import, with 16 dataset slots per account. Larger datasets can be sampled
in separate imports or downloaded from their source repository. Audio, images,
and other binary data are not imported as model input.

In browser chat, choose a saved dataset in **Knowledge**. Simple keyword
matching retrieves up to three relevant snippets, capped to about 1,000
characters, and supplies them as reference context. This is lightweight retrieval,
not training, fine-tuning, embeddings or a full dataset analysis engine.
Dataset text is untrusted and may contain misleading or instruction-like content.
It is not sent to external model APIs, but imported data and generated replies
sync to Supabase. Model quality and answer correctness are not guaranteed.

For a fresh Supabase project, apply `sql/setup.sql` followed by
`sql/library.sql`. The deployed project already has both schemas. Each library
row has RLS, an authenticated-owner policy, and a per-account slot limit.

## Use the hosted app

1. Open https://thecrazy8.github.io/corpocrusherAI/ and register or sign in.
2. Create a conversation. The default **Browser AI (free)** backend uses
   SmolLM2-135M-Instruct locally via Transformers.js 3.8.1 and WebAssembly.
3. The first message downloads roughly 140 MB of public model files, plus the
   runtime and tokenizer. Subsequent messages reuse the loaded model; the
   browser may cache the files for future sessions. Use Wi-Fi if needed.
4. Send a short prompt. Generation streams in the UI and both messages are saved
   together to your Supabase account after successful generation. Stop cancels
   local generation without saving the draft.
5. If the model fails, try the [compatibility check](https://thecrazy8.github.io/corpocrusherAI/check-ai.html)
   or a desktop browser, and use Cloud storage demo to check persistence.

The small 135M model is intended for lightweight experimentation, not the
quality of a large cloud chatbot. It does not browse the web or run tools, and
may give wrong or repetitive answers. The CPU/WASM runtime does not require
WebGPU; speed and memory compatibility vary by browser. Local inputs are
limited to 1,536 tokens with older conversation turns dropped to fit, and each
reply to 160 generated tokens.

Model weights: [SmolLM2-135M-Instruct (Apache-2.0)](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct);
[ONNX MHA conversion](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX-MHA).
The browser fetches public model/runtime files, not remote inference.
No API key or third-party inference account is needed.
Your account and stored conversations remain in Supabase, not solely on-device.

## Hosted deployment quick start

- Website: https://thecrazy8.github.io/corpocrusherAI/
- Supabase project: `https://hkzeaylunsdpivzzxzib.supabase.co`
- The browser already includes the **publishable** Supabase connection key. It does not contain private model API keys.
- Cloud storage demo lets signed-in users test database persistence without any Python server. It does not generate AI responses.
- The deployed Python API is https://corpocrusher-ai-api.onrender.com (free instance). It remains optional for browser AI.
- [Deploy the Python API on Render (Free plan)](https://render.com/deploy?repo=https%3A%2F%2Fgithub.com%2FTheCrazy8%2FcorpocrusherAI) using `render.yaml`. Review the selected plan before deploying. Render's free instance spins down when idle and can take about a minute to wake.
- Once Render reports a successful deploy, copy the exact HTTPS service URL from its dashboard. Open `docs/config.js` and add that URL as a trusted backend. Do not guess the URL: the application passes user authentication tokens to the configured backend.
- The CORS origin and Supabase settings are already specified in the Blueprint. No separate Render database is required.
- For externally hosted AI replies through Python, set `MODEL_PROVIDERS` and the appropriate model credential in the **Render environment settings**, and set `ALLOWED_USER_IDS` to your account UUID(s). No provider key belongs in source code.
- Supabase Auth Site URL should be `https://thecrazy8.github.io/corpocrusherAI/`; permit that URL and `http://localhost:8080/` as redirect URLs.

## What actually works in this version

- Email/password account registration, sign-in and sign-out using Supabase Auth.
- Create, view, refresh and delete cloud-synced conversations.
- Python API authenticates every chat request with your Supabase user token.
- Row Level Security and a composite foreign key isolate each user's data.
- On-device generation with a Web Worker, cancellation, progress, streaming preview, and bounded recent conversation context.
- Six prompt-based operating modes; provider adapters for OpenAI-compatible
  chat-completion APIs, including local model servers with compatible endpoints.
- Demo mode (no generative AI), explicit provider selection, automatic ordered
  fallback, optional sequential two-model draft/review.
- Frontend endpoints configured by the operator; local, self-hosted and cloud
  installations run the same API. Docker packaging included.
- Twelve automated tests with mocked Supabase and model endpoints.

This starter does not yet have realtime updates, local-only or E2E encrypted
chats, graph/vector memory, agent execution, plugins, uploads, PWA installation,
passkeys, collaboration, or generated artifacts. Those are future modules.
"Local backend" only means local Python/model computation: account authentication
and synchronized history still use Supabase. Do not use it for local-only data.

## 1. Create your Supabase project

1. Create a new project at https://supabase.com/dashboard.
2. In its SQL Editor, run the entire contents of `sql/setup.sql` once, then `sql/library.sql`.
3. Confirm email/password signups are enabled. Keep email confirmation enabled
   for public signups and configure reliable email delivery if going public.
4. Under Auth URL Configuration, set the Site URL to your GitHub Pages project
   URL (such as https://YOUR_USERNAME.github.io/YOUR_REPO/) and add that exact
   URL plus http://localhost:8080/ to permitted redirect URLs.
5. Copy the project URL and **publishable** API key from project settings.
   Never use a secret or service-role key for this starter.

Before inviting other users, test with two disposable accounts: create chats in
both, and verify neither account can read, modify, or delete the other's rows.
The included tests check server-side behavior using mocks, not live RLS.

## 2. Configure and run Python

Install Python 3.12+, then from this repository:

    python -m venv .venv

Activate on Linux/macOS: `source .venv/bin/activate`
or on Windows PowerShell: `.venv\Scripts\Activate.ps1`

    python -m pip install -r requirements.txt

Copy `.env.example` to `.env`, then fill in the project URL and publishable key.
Do not commit this file. The local launcher reads simple KEY=value lines, with
unquoted JSON for MODEL_PROVIDERS.

    python run.py

Check http://localhost:8000/health. It should report configured:true if the two
Supabase configuration values are set. This does not validate them.

## 3. Configure and run the website

Edit `docs/config.js` with the same public project URL and publishable key.
Keep the Local development endpoint enabled for this first test.

In a separate terminal, run:

    python -m http.server 8080 --directory docs

Open http://localhost:8080/ in your browser, register, confirm your email,
sign in, create a conversation, and send a message in Demo mode. Refresh the
page to see the persisted messages. Demo mode confirms the wiring; it is not
a language model. The pinned supabase-js 2.120.1 script loads from jsDelivr.
A production build should vendor the verified bundle with integrity checking
or use an npm build with a committed dependency lockfile.

## 4. Connect real language models

Set MODEL_PROVIDERS to a JSON array in .env. For example:

    MODEL_PROVIDERS=[{"name":"local","base_url":"http://127.0.0.1:11434/v1","model":"YOUR_INSTALLED_MODEL"},{"name":"cloud","base_url":"https://api.openai.com/v1","model":"YOUR_MODEL","key_env":"CLOUD_MODEL_KEY"}]

Replace values with a compatible installed model or a model available to your
provider account. Model endpoint must implement POST /chat/completions and
support the standard text messages and max_tokens fields. Some providers or
models require additional adapter code.

For a cloud provider, put its API key **only** in your backend environment:

    CLOUD_MODEL_KEY=your_private_key

In Supabase Authentication > Users, copy your user UUID into
ALLOWED_USER_IDS. Real models are disabled for accounts not on that list.
Restart Python and select a model in the browser.

- Demo: no model charges.
- Auto: tries configured providers in order until one succeeds.
- Explicit model: uses only that provider.
- Review: first model drafts, second model reviews and produces the final answer.
  It is not independent fact verification; can charge for two calls.

Real providers receive selected recent chat messages. Do not send confidential
content to providers you do not trust. Even when using a local model, the
cloud chat database still contains messages.

## 5. Publish with GitHub Pages

1. Create a repository and commit the project files. Never commit .env, model
   secrets, tokens, or a private Supabase API key.
2. Under Settings > Pages, choose Deploy from a branch, your default branch,
   and the /docs folder. The .nojekyll file is already provided.
3. Deploy the Python backend separately (see below).
4. Uncomment/add its HTTPS URL in docs/config.js under backends.
   Only list backend hosts you control: the website sends the user's Supabase
   bearer token to the selected host.
5. Configure the backend's ALLOWED_ORIGINS to include the exact website origin,
   e.g. https://YOUR_USERNAME.github.io (origin has no repository path).
6. Set the corresponding Supabase Auth redirect URLs as in step 1. Recommit the
   public config and verify registration, sign-in, and a demo conversation.

GitHub Pages does not run the Python server. Leaving the entire repo public is
safe only if secrets remain external; /docs is the published frontend.

## 6. Backend deployment choices

- Cloud: deploy the Dockerfile to a Python/container host; inject the environment
  configuration as host secrets. Route HTTPS to container port 8000; use an
  HTTPS deployment URL in docs/config.js.
- Self-hosted: same container or virtualenv on your server behind a trusted HTTPS
  reverse proxy. Do not publish a plaintext Python API.
- Local: run.py binds to loopback by default; serve the frontend locally for the
  most reliable connection. A GitHub Pages HTTPS page can be blocked from calling
  a loopback HTTP API by browser policies; the local frontend avoids this issue.
  The default CSP allows HTTPS endpoints and only the standard local port 8000.
  Adjust CSP deliberately if you change the loopback port.

Set the origin allowlist on each backend, and configure the same Supabase project
if you want to switch compute backends while keeping your account/history.

## Tests

    python -m unittest discover -s tests -v
    node test-browser-ai.cjs

The Node test uses mocks for the browser worker and validates request handling, bounded history, model switching, model reuse, streamed output, cancellation, model file links, dataset parsing and bounded keyword retrieval. Use the hosted compatibility test for actual model inference.

Mocked tests cover auth failures, cross-user conversation rejection, persistence
request shape, allowlist, fallback, draft/review, rate limit, and failed generation.
No real cloud environment or paid provider is required for automated tests.

## Security and production readiness

This is an early development preview. It should not be advertised as production
ready. Before open public deployment add distributed usage limits and spending
quotas, request concurrency limits, abuse prevention, account deletion,
monitoring with redacted logs, dependency locking/auditing, verified browser
CSP/script integrity, live integration tests, backup/restore and a security
review. The current server rate limiter is per process and resets on restart. Browser AI streams a draft; the Python API does not stream. There is no idempotent request recovery, so refresh the conversation before retrying ambiguous failures. The UI shows the latest 200 messages; model
context is bounded to 16 recent messages and 24,000 history characters.
The server never uses a Supabase service-role key, and clients can alter only
their own authorized rows. Stored assistant text is not proof of provenance.
The browser renders model output as text, not executable HTML.

## Roadmap

1. Stable auth, cloud chat, server deployment, settings, model routing (v0.1).
2. User/persona configuration, project organization, local persistence.
3. Vector memory, citations, knowledge indexing, privacy modes and sync.
4. Sandboxed tool engine, task approval, agents, scheduling, auditing.
5. Multimodal providers, artifacts, editing, PWA and voice.
6. Collaboration, plugin ecosystem, advanced reasoning/evaluation, adapters,
   distribution and operational hardening.

See ARCHITECTURE.md for the module boundaries.
