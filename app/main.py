import logging
import time
from urllib.parse import urlparse
from uuid import UUID, uuid4

from fastapi import (
    BackgroundTasks,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from app.logging_config import configure_logging, request_id_context


configure_logging()
logger = logging.getLogger(__name__)

from app.schemas.request import InvestigationRequest
from app.schemas.session import RepositoryStatus, SessionCreateRequest, SessionResponse
from app.agents.investigation_agent import investigate_repository
from app.tools.repository_tools import clone_repository
from app.storage.session_store import create_session, get_session, update_repository_status

app = FastAPI(
    title="Codebase Investigation Agent",
    description="An AI agent that investigates GitHub repositories",
    version="1.0.0"
)

INVESTIGATION_TIMEOUT_SECONDS = 120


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
        logger.info(
            "http_request_finished method=%s path=%s status=%d duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started_at) * 1000,
        )
        return response
    except Exception:
        logger.exception("http_request_failed method=%s path=%s", request.method, request.url.path)
        raise
    finally:
        request_id_context.reset(token)


@app.get("/")
def home():
    return {
        "message": "Codebase Investigation Agent is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


def clone_repository_for_session(session_id: UUID, github_url: str) -> None:
    update_repository_status(session_id, RepositoryStatus.CLONING)
    try:
        repository_path = clone_repository(github_url)
    except Exception:
        update_repository_status(session_id, RepositoryStatus.FAILED)
        logger.exception(
            "session_repository_clone_failed session_id=%s",
            session_id,
        )
    else:
        update_repository_status(
            session_id,
            RepositoryStatus.READY,
            repository_path,
        )


@app.post("/api/v1/sessions", response_model=SessionResponse, status_code=201)
def create_session_endpoint(
    request: SessionCreateRequest,
    background_tasks: BackgroundTasks,
):
    session = create_session(str(request.github_url))
    background_tasks.add_task(
        clone_repository_for_session,
        session.session_id,
        str(request.github_url),
    )
    return session


@app.get("/api/v1/sessions/{session_id}", response_model=SessionResponse)
def get_session_endpoint(session_id: UUID):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.websocket("/api/v1/sessions/{session_id}/ws")
async def session_websocket(websocket: WebSocket, session_id: str):
    try:
        parsed_session_id = UUID(session_id)
    except ValueError:
        await websocket.close(code=1008, reason="Invalid session ID.")
        return

    session = get_session(parsed_session_id)
    if session is None:
        await websocket.close(code=1008, reason="Session not found.")
        return
    if session.status.value != "ACTIVE":
        await websocket.close(code=1008, reason="Session is not active.")
        return

    await websocket.accept()
    await websocket.send_json(
        {
            "session_id": str(session.session_id),
            "repository_status": session.repository_status.value,
        }
    )
    try:
        while True:
            await websocket.receive()
    except WebSocketDisconnect:
        logger.info("session_websocket_disconnected session_id=%s", session.session_id)


@app.post("/api/v1/investigate")
def investigate(request: InvestigationRequest, http_request: Request):
    parsed_url = urlparse(str(request.github_url))
    repository_parts = [part for part in parsed_url.path.strip("/").split("/") if part]
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != "github.com"
        or parsed_url.username
        or parsed_url.password
        or len(repository_parts) != 2
    ):
        raise HTTPException(
            status_code=422,
            detail="github_url must be an HTTPS GitHub repository URL (owner/repository).",
        )

    try:
        repo_path = clone_repository(str(request.github_url))
    except (RuntimeError, OSError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    try:
        # answer = investigate_repository(repo_path, request.question)
        deadline = time.monotonic() + INVESTIGATION_TIMEOUT_SECONDS

        answer = investigate_repository(
            repo_path,
            request.question,
            deadline=deadline,
        )
    except TimeoutError as error:
        raise HTTPException(
            status_code=504,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Repository investigation failed: {error}",
        ) from error

    return {
        "answer": answer,
        "github_url": str(request.github_url),
        "question": request.question,
    }
