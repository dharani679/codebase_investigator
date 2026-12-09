import asyncio
import logging
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.logging_config import configure_logging, request_id_context


configure_logging()
logger = logging.getLogger(__name__)

from app.agents.investigation_agent import investigate_repository
from app.run_store import (
    IdempotencyConflict,
    hash_request,
    run_store,
)
from app.schemas.request import InvestigationRequest
from app.tools.repository_tools import clone_repository


def _investigate_run(run_id: str) -> None:
    if not run_store.claim_queued_run(run_id):
        logger.info("run_worker_skipped run_id=%s reason=already_claimed", run_id)
        return

    run = run_store.get(run_id)
    if run is None:
        logger.error("run_worker_missing run_id=%s", run_id)
        return

    parsed_url = urlparse(run["github_url"])
    repository_name = "/".join(
        part for part in parsed_url.path.strip("/").split("/") if part
    )
    stage = "clone"
    logger.info("run_started run_id=%s repository=%s", run_id, repository_name)
    try:
        repo_path = clone_repository(run["github_url"])
        run_store.set_status(run_id, "investigating")
        stage = "investigation"
        answer = investigate_repository(repo_path, run["question"], run_id=run_id)
        run_store.complete(run_id, answer)
        logger.info("run_finished run_id=%s", run_id)
    except Exception:
        logger.exception("run_failed run_id=%s stage=%s", run_id, stage)
        safe_error = f"{stage.capitalize()} failed. Check server logs for run_id={run_id}."
        try:
            run_store.fail(run_id, safe_error)
        except Exception:
            logger.exception("run_failure_persist_failed run_id=%s", run_id)


@asynccontextmanager
async def lifespan(application: FastAPI):
    queued_run_ids = run_store.queued_run_ids()
    application.state.recovery_tasks = []
    if queued_run_ids:
        logger.warning("queued_runs_recovered count=%d", len(queued_run_ids))
    for run_id in queued_run_ids:
        task = asyncio.create_task(asyncio.to_thread(_investigate_run, run_id))
        application.state.recovery_tasks.append(task)
    yield


app = FastAPI(
    title="Codebase Investigation Agent",
    description="An AI agent that investigates GitHub repositories",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_http_requests(request: Request, call_next):
    request_id = str(uuid4())
    request.state.request_id = request_id
    token = request_id_context.set(request_id)
    started_at = time.perf_counter()
    logger.info("http_request_started method=%s path=%s", request.method, request.url.path)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        logger.info(
            "http_request_finished method=%s path=%s status=%d duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response
    except Exception:
        logger.exception("http_request_failed method=%s path=%s", request.method, request.url.path)
        raise
    finally:
        request_id_context.reset(token)


@app.get("/")
def home():
    return {"message": "Codebase Investigation Agent is running!"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


def _validate_github_url(github_url: str) -> None:
    parsed_url = urlparse(github_url)
    repository_parts = [part for part in parsed_url.path.strip("/").split("/") if part]
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != "github.com"
        or parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
        or len(repository_parts) != 2
    ):
        raise HTTPException(
            status_code=422,
            detail="github_url must be an HTTPS GitHub repository URL (owner/repository).",
        )


def _run_response(run: dict) -> dict:
    return {
        "run_id": run["run_id"],
        "status": run["status"],
        "github_url": run["github_url"],
        "answer": run["answer"],
        "error": run["error"],
        "created_at": run["created_at"],
        "updated_at": run["updated_at"],
        "status_url": f"/api/v1/runs/{run['run_id']}",
    }


@app.post("/api/v1/investigate")
def investigate(
    request: InvestigationRequest,
    background_tasks: BackgroundTasks,
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
):
    _validate_github_url(str(request.github_url))
    try:
        normalized_key = str(UUID(idempotency_key))
    except (ValueError, AttributeError) as error:
        raise HTTPException(
            status_code=422,
            detail="Idempotency-Key must be a valid UUID.",
        ) from error

    github_url = str(request.github_url)
    body_hash = hash_request(github_url, request.question)
    new_run_id = str(uuid4())
    try:
        run, is_new = run_store.create_or_get(
            run_id=new_run_id,
            idempotency_key=normalized_key,
            request_hash=body_hash,
            github_url=github_url,
            question=request.question,
        )
    except IdempotencyConflict as error:
        raise HTTPException(
            status_code=409,
            detail="This Idempotency-Key was already used with a different request.",
        ) from error

    if is_new:
        background_tasks.add_task(_investigate_run, run["run_id"])
        logger.info("run_enqueued run_id=%s", run["run_id"])

    response = _run_response(run)
    status_code = 200 if run["status"] in {"completed", "failed"} else 202
    return JSONResponse(
        status_code=status_code,
        content=response,
        headers={"Location": response["status_url"]},
    )


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str):
    try:
        normalized_run_id = str(UUID(run_id))
    except (ValueError, AttributeError) as error:
        raise HTTPException(status_code=404, detail="Investigation run not found.") from error

    run = run_store.get(normalized_run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Investigation run not found.")
    return _run_response(run)
