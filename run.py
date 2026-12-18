"""Development/self-host launcher; reads simple KEY=value lines from .env."""
from pathlib import Path
import os
import uvicorn
def load_env_file(path: Path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line=line.strip()
            if not line or line.startswith("#"): continue
            key,value=line.split("=",1)
            os.environ.setdefault(key.strip(),value.strip())
if __name__=="__main__":
    load_env_file(Path(__file__).with_name(".env"))
    uvicorn.run("backend.main:app", host=os.getenv("HOST","127.0.0.1"), port=int(os.getenv("PORT","8000")))
