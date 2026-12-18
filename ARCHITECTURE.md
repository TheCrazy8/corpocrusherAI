# ModularAI architecture

## Long-term design

Browser (GitHub Pages) -> selectable trusted Python API -> model router
                       -> Supabase Auth/PostgreSQL/Storage/Realtime

The Python API uses the caller's Supabase token to access conversation rows.
Cloud, self-hosted, and local installations use the same account identity.
Future local-only processing will need a separate local storage/auth mode, not
just a different server URL.

| Module | Current implementation | Planned |
|---|---|---|
| Identity | Supabase login/signup/logout | Passkeys, profiles, teams, recovery, guest mode |
| Storage | Conversations, messages, RLS | Projects, settings, objects, local encryption, sync |
| Models | HTTP adapters, fallback, review | Capability routing, privacy/cost budgets, multimodal |
| Reasoning | Mode-specific prompts and review | Symbolic tools, evaluation, planning, independent agents |
| Memory | Recent chat history | Episodic/semantic/procedural memory, vectors and graph |
| Tools | None | Typed tool registry, MCP, sandbox, permissions |
| Agents | None | Durable task queue, scheduling, approvals and cancellation |
| Artifacts | None | Files, document editors, versions and previews |
| Personas | Prompt-based presets | Editable personas with scoped memory and permissions |
| Learning | None | User-approved feedback, reusable workflows, optional adapters |
| Privacy | RLS, allowlist, no client secrets | E2EE, retention, local-only mode, approved routing |

Future modules must keep tenant data isolated at every authorization layer.
Untrusted documents and tool results must never grant permissions, and model
output must not automatically execute privileged actions. Design agent grants,
task leases, budgets, and audit records before enabling any background action.

## Repository layout

- backend/config.py — server configuration and model registry
- backend/models.py — provider protocol and orchestration
- backend/store.py — authenticated Supabase REST data access
- backend/main.py — FastAPI, CORS, access control and chat endpoints
- docs/ — static GitHub Pages frontend and public configuration
- sql/setup.sql — initial schema and RLS
- tests/ — mocked integration checks
- Dockerfile / run.py — deployment and local launch
