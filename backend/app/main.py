"""FastAPI entry point. All routes live under /api (Vite proxies /api to port 8000)."""

from fastapi import APIRouter, FastAPI

from . import settings

app = FastAPI(title="Just Dance Clone API")
api = APIRouter(prefix="/api")


@api.get("/health")
def health() -> dict:
    return {"ok": True}


api.include_router(settings.router)
app.include_router(api)
