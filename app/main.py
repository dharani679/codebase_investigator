import asyncio
from contextlib import asynccontextmanager, suppress
import logging
import os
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
from app.agents.investigation_agent import (
    investigate_repository,
    update_conversation_summary,
)
from app.tools.repository_tools import clone_repository
from app.storage.session_store import (
    begin_conversation_turn,
    complete_conversation_turn,
    create_session,
    fail_conversation_turn,
    get_recent_conversation_messages,
    get_conversation_summary,
    get_session,
    expire_inactive_sessions,
    purge_expired_sessions,
    claim_repository_clone,
    update_repository_status,
)


SESSION_EXPIRY_CHECK_INTERVAL_SECONDS = int(
    os.getenv("SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", "900")
)
if SESSION_EXPIRY_CHECK_INTERVAL_SECONDS <= 0:
    raise ValueError("SESSION_EXPIRY_CHECK_INTERVAL_SECONDS must be positive.")


async def _periodic_session_expiry() -> None:
    while True:
        try:
            expired_sessions = await asyncio.to_thread(expire_inactive_sessions)
            if expired_sessions:
                logger.info(
                    "session_expiry_run_completed expired_session_count=%d",
                    len(expired_sessions),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("session_expiry_run_failed")

        try:
            deleted_sessions = await asyncio.to_thread(purge_expired_sessions)
            logger.info(
                "expired_session_cleanup_completed deleted_session_count=%d",
                deleted_sessions,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("expired_session_cleanup_failed")

        await asyncio.sleep(SESSION_EXPIRY_CHECK_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(application: FastAPI):
    expiry_task = asyncio.create_task(
        _periodic_session_expiry(),
        name="session-expiry",
    )
    application.state.session_expiry_task = expiry_task
    logger.info(
        "session_expiry_task_started interval_seconds=%d",
        SESSION_EXPIRY_CHECK_INTERVAL_SECONDS,
    )
    try:
        yield
    finally:
        expiry_task.cancel()
        with suppress(asyncio.CancelledError):
            await expiry_task
        logger.info("session_expiry_task_stopped")


app = FastAPI(
    title="Codebase Investigation Agent",
    description="An AI agent that investigates GitHub repositories",
    version="1.0.0",
    lifespan=lifespan,
)

INVESTIGATION_TIMEOUT_SECONDS = 120
WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS = int(
    os.getenv("WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", "10")
)
if WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS <= 0:
    raise ValueError("WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS must be positive.")


async def _monitor_websocket_session(
    websocket: WebSocket,
    session_id: UUID,
    send_lock: asyncio.Lock,
    connection_closed: asyncio.Event,
) -> None:
    while True:
        await asyncio.sleep(WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS)
        try:
            session = await asyncio.to_thread(get_session, session_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "websocket_session_status_check_failed session_id=%s", session_id
            )
            continue

        if session is not None and session.status.value == "ACTIVE":
            continue

        reason = "Session not found." if session is None else "Session is no longer active."
        async with send_lock:
            if connection_closed.is_set():
                return
            connection_closed.set()
            try:
                await websocket.close(code=1008, reason=reason)
            except (RuntimeError, WebSocketDisconnect):
                logger.info(
                    "websocket_session_close_after_status_change_failed session_id=%s",
                    session_id,
                )
        return


async def _send_websocket_json(
    websocket: WebSocket,
    payload: dict,
    send_lock: asyncio.Lock,
    connection_closed: asyncio.Event,
) -> None:
    async with send_lock:
        if connection_closed.is_set():
            return
        try:
            await websocket.send_json(payload)
        except (RuntimeError, WebSocketDisconnect):
            connection_closed.set()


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
    if not claim_repository_clone(session_id):
        logger.info(
            "session_repository_clone_claim_rejected session_id=%s",
            session_id,
        )
        return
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

    send_lock = asyncio.Lock()
    connection_closed = asyncio.Event()
    await websocket.accept()
    await _send_websocket_json(
        websocket,
        {
            "session_id": str(session.session_id),
            "repository_status": session.repository_status.value,
        },
        send_lock,
        connection_closed,
    )
    monitor_task = asyncio.create_task(
        _monitor_websocket_session(
            websocket, parsed_session_id, send_lock, connection_closed
        ),
        name=f"session-status-monitor-{parsed_session_id}",
    )
    receive_task = None
    try:
        try:
            conversation_history = await asyncio.to_thread(
                get_recent_conversation_messages, parsed_session_id
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error(
                "websocket_conversation_history_load_failed "
                "session_id=%s error_type=%s",
                parsed_session_id,
                type(error).__name__,
            )
            await _send_websocket_json(
                websocket,
                {
                    "type": "error",
                    "message": "Conversation history could not be loaded.",
                },
                send_lock,
                connection_closed,
            )
            async with send_lock:
                if not connection_closed.is_set():
                    connection_closed.set()
                    try:
                        await websocket.close(
                            code=1011,
                            reason="Conversation history could not be loaded.",
                        )
                    except (RuntimeError, WebSocketDisconnect):
                        pass
            return

        await _send_websocket_json(
            websocket,
            {
                "type": "history",
                "messages": [
                    {"role": message["role"], "content": message["content"]}
                    for message in conversation_history
                ],
            },
            send_lock,
            connection_closed,
        )

        while True:
            if connection_closed.is_set():
                break
            receive_task = asyncio.create_task(websocket.receive_json())
            done, _ = await asyncio.wait(
                {receive_task, monitor_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if monitor_task in done:
                if not receive_task.done():
                    receive_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await receive_task
                receive_task = None
                break

            try:
                message = receive_task.result()
            except ValueError:
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": "Message must be valid JSON.",
                    },
                    send_lock,
                    connection_closed,
                )
                receive_task = None
                continue
            except WebSocketDisconnect:
                break
            receive_task = None

            if not isinstance(message, dict) or message.get("type") != "question":
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": 'Expected a message with type "question".',
                    },
                    send_lock,
                    connection_closed,
                )
                continue

            question = message.get("question")
            if not isinstance(question, str) or not question.strip():
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": "Question must be a non-empty string.",
                    },
                    send_lock,
                    connection_closed,
                )
                continue
            question = question.strip()
            logger.info(
                "websocket_question_received session_id=%s question_length=%d",
                parsed_session_id,
                len(question),
            )

            current_session = get_session(parsed_session_id)
            if current_session is None:
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": "Session not found.",
                    },
                    send_lock,
                    connection_closed,
                )
                continue
            if current_session.repository_status != RepositoryStatus.READY:
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": (
                            "Repository is not ready. "
                            f"Current status: {current_session.repository_status.value}."
                        ),
                    },
                    send_lock,
                    connection_closed,
                )
                continue

            try:
                turn_id, lease_owner_token = begin_conversation_turn(
                    parsed_session_id, question
                )
            except Exception as error:
                logger.warning(
                    "websocket_conversation_turn_begin_failed session_id=%s error_type=%s",
                    parsed_session_id,
                    type(error).__name__,
                )
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": str(error),
                    },
                    send_lock,
                    connection_closed,
                )
                continue

            def persist_turn_failure(status: str, operation: str) -> None:
                try:
                    fail_conversation_turn(
                        parsed_session_id, turn_id, lease_owner_token, status
                    )
                except Exception as persistence_error:
                    logger.error(
                        "websocket_turn_failure_persistence_failed "
                        "session_id=%s turn_id=%s status=%s operation=%s error_type=%s",
                        parsed_session_id,
                        turn_id,
                        status,
                        operation,
                        type(persistence_error).__name__,
                    )

            try:
                conversation_history = get_recent_conversation_messages(
                    parsed_session_id
                )
            except Exception:
                persist_turn_failure("FAILED", "history_load")
                logger.exception(
                    "websocket_conversation_history_load_failed session_id=%s turn_id=%s",
                    parsed_session_id,
                    turn_id,
                )
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": "Conversation history could not be loaded.",
                    },
                    send_lock,
                    connection_closed,
                )
                continue

            try:
                conversation_summary = get_conversation_summary(parsed_session_id)
            except Exception as error:
                conversation_summary = None
                logger.warning(
                    "websocket_conversation_summary_load_failed "
                    "session_id=%s turn_id=%s error_type=%s",
                    parsed_session_id,
                    turn_id,
                    type(error).__name__,
                )

            try:
                investigation_started_at = time.perf_counter()
                logger.info(
                    "websocket_investigation_started session_id=%s history_message_count=%d",
                    parsed_session_id,
                    len(conversation_history),
                )
                answer = await asyncio.to_thread(
                    investigate_repository,
                    current_session.local_repository_path,
                    question,
                    deadline=time.monotonic() + INVESTIGATION_TIMEOUT_SECONDS,
                    conversation_history=conversation_history,
                    conversation_summary=conversation_summary,
                )
            except asyncio.CancelledError:
                persist_turn_failure("FAILED", "investigation_cancelled")
                raise
            except TimeoutError as error:
                persist_turn_failure("TIMED_OUT", "investigation_timeout")
                logger.warning(
                    "websocket_investigation_timed_out session_id=%s turn_id=%s "
                    "duration_ms=%.1f error_type=%s",
                    parsed_session_id,
                    turn_id,
                    (time.perf_counter() - investigation_started_at) * 1000,
                    type(error).__name__,
                )
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": str(error),
                    },
                    send_lock,
                    connection_closed,
                )
            except Exception as error:
                persist_turn_failure("FAILED", "investigation_error")
                logger.error(
                    "websocket_investigation_failed session_id=%s turn_id=%s "
                    "duration_ms=%.1f error_type=%s",
                    current_session.session_id,
                    turn_id,
                    (time.perf_counter() - investigation_started_at) * 1000,
                    type(error).__name__,
                )
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "error",
                        "message": f"Repository investigation failed: {error}",
                    },
                    send_lock,
                    connection_closed,
                )
            else:
                logger.info(
                    "websocket_investigation_completed session_id=%s duration_ms=%.1f",
                    parsed_session_id,
                    (time.perf_counter() - investigation_started_at) * 1000,
                )
                try:
                    complete_conversation_turn(
                        parsed_session_id, turn_id, lease_owner_token, answer
                    )
                except asyncio.CancelledError:
                    persist_turn_failure("FAILED", "completion_cancelled")
                    raise
                except Exception as error:
                    persist_turn_failure("FAILED", "completion_error")
                    logger.error(
                        "websocket_conversation_turn_completion_failed "
                        "session_id=%s turn_id=%s error_type=%s",
                        parsed_session_id,
                        turn_id,
                        type(error).__name__,
                    )
                    await _send_websocket_json(
                        websocket,
                        {
                            "type": "error",
                            "message": (
                                "Investigation completed, but conversation "
                                "history could not be saved."
                            ),
                        },
                        send_lock,
                        connection_closed,
                    )
                    continue

                logger.info(
                    "websocket_conversation_turn_completed session_id=%s turn_id=%s",
                    parsed_session_id,
                    turn_id,
                )
                try:
                    await asyncio.to_thread(
                        update_conversation_summary, parsed_session_id
                    )
                except Exception as error:
                    logger.warning(
                        "websocket_conversation_summary_update_failed "
                        "session_id=%s turn_id=%s error_type=%s",
                        parsed_session_id,
                        turn_id,
                        type(error).__name__,
                    )
                logger.info(
                    "websocket_answer_ready session_id=%s turn_id=%s",
                    parsed_session_id,
                    turn_id,
                )
                await _send_websocket_json(
                    websocket,
                    {
                        "type": "response",
                        "answer": answer,
                    },
                    send_lock,
                    connection_closed,
                )
    except WebSocketDisconnect:
        logger.info("session_websocket_disconnected session_id=%s", session.session_id)
    finally:
        connection_closed.set()
        if receive_task is not None and not receive_task.done():
            receive_task.cancel()
            with suppress(asyncio.CancelledError):
                await receive_task
        monitor_task.cancel()
        with suppress(asyncio.CancelledError):
            await monitor_task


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
