from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import vector_store
from app.routers import insights, search, transcripts, upload


@asynccontextmanager
async def lifespan(app: FastAPI):
    await vector_store.initialize()
    yield


app = FastAPI(title="Interview Intelligence Engine", lifespan=lifespan)

app.include_router(transcripts.router)
app.include_router(search.router)
app.include_router(insights.router)
app.include_router(upload.router)

app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
async def root():
    return FileResponse("frontend/index.html")


@app.get("/health")
async def health():
    from app.embeddings import VOYAGE_ENABLED
    return {
        "status": "ok",
        "index_size": vector_store.size(),
        "voyage_enabled": VOYAGE_ENABLED,
    }
