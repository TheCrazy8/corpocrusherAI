"""ModularAI API: same application for cloud, self-hosted and local servers."""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import time
from uuid import UUID
import httpx
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import Literal
from .config import Settings
from .models import Router, ModelError
from .store import Store

class ChatRequest(BaseModel):
    conversation_id: UUID
    prompt: str = Field(min_length=1, max_length=8000)
    mode: Literal["assistant","companion","developer","researcher","creative","productivity"] = "assistant"
    model: str = Field(default="demo", max_length=80)

def create_app(settings: Settings | None = None, transport=None):
    cfg = settings or Settings.from_env()
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=15, transport=transport, follow_redirects=False, trust_env=False) as client:
            app.state.client = client
            yield
    app = FastAPI(title="ModularAI", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(cfg.origins), allow_methods=["GET","POST"],
                       allow_headers=["Authorization","Content-Type"], allow_credentials=False)
    bearer = HTTPBearer(auto_error=False)
    usage = defaultdict(deque)

    async def identity(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if not credentials: raise HTTPException(401, "Sign in first")
        if not cfg.url or not cfg.publishable_key: raise HTTPException(503, "Server is not configured")
        store = Store(cfg, app.state.client, credentials.credentials)
        uid = await store.user()
        return store, uid

    @app.get("/health")
    async def health():
        return {"status":"ok", "configured":bool(cfg.url and cfg.publishable_key)}

    @app.get("/v1/models")
    async def models(user=Depends(identity)):
        return {"models":[{"id":"demo","label":"Demo (no AI)","remote":False},
            {"id":"auto","label":"Automatic / fallback","remote":any(p.remote for p in cfg.providers)}] +
            [{"id":p.name,"label":p.name,"remote":p.remote} for p in cfg.providers] +
            ([{"id":"review","label":"Two-model review","remote":any(p.remote for p in cfg.providers)}] if len(cfg.providers)>1 else [])}

    @app.post("/v1/chat")
    async def chat(body:ChatRequest, user=Depends(identity)):
        store, uid = user
        prompt = body.prompt.strip()
        if not prompt: raise HTTPException(422, "Please enter a message")
        # Default: paid/real models are disabled for all accounts unless explicitly allowlisted.
        if body.model != "demo" and cfg.providers and uid not in cfg.allowed_users:
            raise HTTPException(403, "This account is not authorized to use configured AI models")
        now = time.monotonic()
        q = usage[uid]
        while q and now-q[0]>=60: q.popleft()
        if len(q)>=cfg.requests_per_minute: raise HTTPException(429,"Rate limit exceeded; try again later")
        q.append(now)
        history = await store.history(str(body.conversation_id), uid)
        # Limit history volume; newest complete messages take priority.
        selected, chars = [], 0
        for msg in reversed(history):
            content = msg["content"][:8000]
            if chars+len(content)>24000: break
            selected.append({"role":msg["role"],"content":content}); chars+=len(content)
        selected.reverse()
        try:
            result = await Router(cfg.providers, app.state.client).generate(
                selected+[{"role":"user","content":prompt}], body.mode, body.model)
        except ModelError as exc:
            raise HTTPException(503, str(exc))
        await store.save_pair(str(body.conversation_id), uid, prompt, result)
        return {"content":result.content,"models":result.models}
    return app

app = create_app()
