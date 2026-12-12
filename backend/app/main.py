from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import analysis, auth, dashboard, reports
from app.core.config import get_settings
from app.database.mongo import connect, ensure_indexes
from app.services.inference import InferenceService


def create_app(db=None, inference: InferenceService | None = None) -> FastAPI:
    s = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = None
        if db is None:
            client, app.state.db = connect(s)
        else:
            app.state.db = db
        try:
            await ensure_indexes(app.state.db)
        except Exception as e:  # MongoDB down: API still starts, requests will fail clearly
            print(f"[warn] MongoDB not reachable: {e}")
        app.state.inference = inference or InferenceService(s.path(s.MODEL_CHECKPOINT))
        if not app.state.inference.ready and not inference:
            app.state.inference.load()  # loaded ONCE, reused for every request
        print("[model]", "ready" if app.state.inference.ready else app.state.inference.error)
        yield
        if client:
            client.close()

    app = FastAPI(title="ForensiX AI API", version="1.0.0", lifespan=lifespan,
                  description="Image forgery detection and localization. Predictions are probabilistic.")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in s.CORS_ORIGINS.split(",") if o.strip()],
                       allow_credentials=True, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])
    for r in (auth.router, analysis.router, dashboard.router, reports.router):
        app.include_router(r)

    @app.get("/api/health", tags=["system"])
    async def health(request: Request):
        svc = request.app.state.inference
        return {"status": "ok", "model_ready": svc.ready, "model_error": svc.error}

    return app


app = create_app()
