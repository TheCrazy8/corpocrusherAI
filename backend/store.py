"""Supabase REST requests run using the authenticated user's token, never a privileged key."""
import httpx
from fastapi import HTTPException
from uuid import UUID
from .config import Settings

class Store:
    def __init__(self, settings: Settings, client: httpx.AsyncClient, token: str):
        self.settings, self.client = settings, client
        self.headers = {"apikey": settings.publishable_key, "Authorization": "Bearer " + token}

    async def request(self, method, path, **kw):
        try:
            r = await self.client.request(method, self.settings.url + path,
                headers=self.headers | kw.pop("headers", {}), **kw)
        except httpx.HTTPError as e:
            raise HTTPException(503, "Cloud storage unavailable") from e
        if r.status_code in (401,403):
            raise HTTPException(401, "Session expired or unauthorized")
        if not r.is_success:
            raise HTTPException(502, "Cloud storage request failed")
        return r.json() if r.content else None

    async def user(self):
        user = await self.request("GET", "/auth/v1/user")
        try:
            return str(UUID(user["id"]))
        except (ValueError, KeyError, TypeError):
            raise HTTPException(401, "Invalid session")

    async def history(self, conversation_id: str, uid: str):
        filters = {"id": "eq."+conversation_id, "user_id": "eq."+uid, "select": "id"}
        conv = await self.request("GET", "/rest/v1/conversations", params=filters)
        if not conv:
            raise HTTPException(404, "Conversation not found")
        messages = await self.request("GET", "/rest/v1/messages", params={
            "conversation_id": "eq."+conversation_id, "user_id": "eq."+uid,
            "select": "role,content", "order":"id.desc", "limit": "16"})
        return list(reversed(messages))

    async def save_pair(self, conversation_id, uid, prompt, result):
        base = {"conversation_id": conversation_id, "user_id": uid}
        await self.request("POST", "/rest/v1/messages", json=[
            base | {"role": "user", "content": prompt, "models":[]},
            base | {"role":"assistant", "content":result.content, "models":list(result.models)}],
            headers={"Prefer":"return=minimal"})
