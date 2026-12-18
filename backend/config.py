"""Server-side configuration. Secrets must never appear in docs/."""
from dataclasses import dataclass
import os, json
from urllib.parse import urlparse

@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    model: str
    key: str
    remote: bool

@dataclass(frozen=True)
class Settings:
    url: str
    publishable_key: str
    origins: tuple[str, ...]
    providers: tuple[Provider, ...]
    allowed_users: frozenset[str]
    requests_per_minute: int

    @classmethod
    def from_env(cls):
        providers = []
        for p in json.loads(os.getenv("MODEL_PROVIDERS", "[]")):
            url = p["base_url"].rstrip("/")
            parsed = urlparse(url)
            if parsed.scheme != "https" and not (
                parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            ):
                raise ValueError("Model URL must use HTTPS or loopback HTTP")
            name = p["name"]
            if name in {"demo", "auto", "review"} or any(x.name == name for x in providers):
                raise ValueError("Duplicate or reserved provider name")
            key = os.getenv(p.get("key_env", ""), "")
            if p.get("key_env") and not key:
                raise ValueError(f"Missing configured API key for {name}")
            providers.append(Provider(name, url, p["model"], key, parsed.hostname not in {"127.0.0.1", "localhost", "::1"}))
        raw = os.getenv("SUPABASE_URL", "").rstrip("/")
        if raw and not raw.startswith("https://"):
            raise ValueError("SUPABASE_URL must use HTTPS")
        origins = tuple(s.strip().rstrip("/") for s in os.getenv("ALLOWED_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080").split(",") if s.strip())
        if "*" in origins:
            raise ValueError("Explicit allowed origins are required")
        return cls(raw, os.getenv("SUPABASE_PUBLISHABLE_KEY", ""), origins, tuple(providers),
                   frozenset(x.strip() for x in os.getenv("ALLOWED_USER_IDS", "").split(",") if x.strip()),
                   max(1, int(os.getenv("REQUESTS_PER_MINUTE", "6"))))
