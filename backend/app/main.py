"""AutoMLOps FastAPI Application Entrypoint."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    auth,
    dashboard,
    datasets,
    deployments,
    experiments,
    ml,
    projects,
    registry,
    retraining,
)
from app.core.config import settings
from app.database.init_db import init_db
from app.ml_engine.algorithms import HAS_SKLEARN, HAS_XGBOOST

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Secure, Web-Based, Multi-User Platform for Generic Machine Learning Model Lifecycle Management",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/api/health", tags=["Health"])
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "native_sklearn_available": HAS_SKLEARN,
        "native_xgboost_available": HAS_XGBOOST,
    }


app.include_router(auth.router, prefix=settings.API_PREFIX)
app.include_router(dashboard.router, prefix=settings.API_PREFIX)
app.include_router(projects.router, prefix=settings.API_PREFIX)
app.include_router(datasets.router, prefix=settings.API_PREFIX)
app.include_router(ml.router, prefix=settings.API_PREFIX)
app.include_router(experiments.router, prefix=settings.API_PREFIX)
app.include_router(registry.router, prefix=settings.API_PREFIX)
app.include_router(deployments.router, prefix=settings.API_PREFIX)
app.include_router(retraining.router, prefix=settings.API_PREFIX)
