import logging
import os

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.routers import billing, chat, embeddings, model
from api.schema import Error
from api.setting import ALLOWED_ORIGINS, API_ROUTE_PREFIX, DESCRIPTION, SUMMARY, TITLE, VERSION

config = {
    "title": TITLE,
    "description": DESCRIPTION,
    "summary": SUMMARY,
    "version": VERSION,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
app = FastAPI(**config)

if "*" in ALLOWED_ORIGINS:
    logging.warning(
        "CORS is configured to allow all origins (*). Set ALLOWED_ORIGINS environment variable to restrict access."
    )

# The API key travels in the Authorization header, so browsers need no cookies (credentials).
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(model.router, prefix=API_ROUTE_PREFIX)
app.include_router(chat.router, prefix=API_ROUTE_PREFIX)
app.include_router(embeddings.router, prefix=API_ROUTE_PREFIX)
app.include_router(billing.router, prefix=API_ROUTE_PREFIX)


@app.get("/health")
async def health():
    """For health check if needed"""
    return {"status": "OK"}


def error_response(status_code: int, message: str, headers: dict | None = None) -> JSONResponse:
    """An error in the OpenAI format: {"error": {"message", "type", "code"}}."""
    return JSONResponse(Error.for_status(status_code, message).model_dump(), status_code=status_code, headers=headers)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request, exc):
    return error_response(exc.status_code, str(exc.detail), exc.headers)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    # Logged with the traceback; the caller gets no internals.
    logging.getLogger(__name__).error("Unhandled error: %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(500, "Internal server error")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    # Report where and why validation failed, without echoing the input values or
    # the server-side traceback that str(exc) includes.
    detail = "; ".join(
        f"{'.'.join(str(loc) for loc in error.get('loc', ()))}: {error.get('msg', 'invalid value')}"
        for error in exc.errors()
    )
    logging.getLogger(__name__).warning(
        "Request validation failed: %s %s - %s", request.method, request.url.path, detail
    )
    return error_response(400, detail or "Invalid request")


if __name__ == "__main__":
    # Run from src/: python -m api.app. Bind to 0.0.0.0 for container environments.
    uvicorn.run("api.app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))  # nosec B104
