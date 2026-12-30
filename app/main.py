import asyncio
from contextlib import asynccontextmanager, suppress
import logging
import os
import time
from threading import Event, Thread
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
from fastapi.middleware.cors import CORSMiddleware
from app.logging_config import configure_logging, request_id_context


configure_logging()
logger = logging.getLogger(__name__)

from app.schemas.request import InvestigationRequest
from app.schemas.session import RepositoryStatus, SessionCreateRequest, SessionResponse
from app.agents.investigation_agent import (
    investigate_repository,
    update_conversation_summary,
)
from app.agents.investigation_task_manager import (
    InvestigationTaskManager,
    TurnCompletionError,
)
from app.tools.repository_tools import clone_repository
from app.storage.session_store import (
    begin_conversation_turn,
    claim_conversation_turn_execution,
    complete_conversation_turn,
    create_session,
    fail_conversation_turn,
    get_recent_conversation_messages,
    get_conversation_summary,
    get_session,
    expire_inactive_sessions,
    purge_expired_sessions,
    claim_repository_clone,
    claim_failed_repository_clone,
    recover_interrupted_repository_clones,
    renew_repository_clone_lease,
    update_repository_status,
)


SESSION_EXPIRY_CHECK_INTERVAL_SECONDS = int(
    os.getenv("SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", "900")
)
REPOSITORY_CLONE_LEASE_RENEW_INTERVAL_SECONDS = 60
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


async def _schedule_recovered_repository_clones(application: FastAPI) -> None:
    try:
        recovered_attempts = await asyncio.to_thread(
            recover_interrupted_repository_clones
        )
    except Exception:
        logger.exception("repository_clone_startup_recovery_failed")
        return

    clone_tasks = application.state.repository_clone_tasks
    for session_id, github_url, owner_token in recovered_attempts:
        try:
            task = asyncio.create_task(
                asyncio.to_thread(
                    clone_repository_for_session,
                    session_id,
                    github_url,
                    owner_token,
                ),
                name=f"repository-clone-recovery-{session_id}",
            )
        except Exception:
            logger.exception(
                "repository_clone_recovery_schedule_failed session_id=%s",
                session_id,
            )
            continue

        clone_tasks.add(task)

        def discard_finished_clone_task(
            finished_task, recovered_session_id=session_id
        ):
            clone_tasks.discard(finished_task)
            if finished_task.cancelled():
                return
            error = finished_task.exception()
            if error is not None:
                logger.error(
                    "repository_clone_recovery_task_failed session_id=%s "
                    "error_type=%s",
                    recovered_session_id,
                    type(error).__name__,
                )

        task.add_done_callback(discard_finished_clone_task)


@asynccontextmanager
async def lifespan(application: FastAPI):
    clone_tasks = set()
    application.state.repository_clone_tasks = clone_tasks
    investigation_manager = InvestigationTaskManager(
        claim_turn=claim_conversation_turn_execution,
        investigator=investigate_repository,
        complete_turn=complete_conversation_turn,
        fail_turn=fail_conversation_turn,
        summary_updater=update_conversation_summary,
        timeout_seconds=INVESTIGATION_TIMEOUT_SECONDS,
    )
    application.state.investigation_task_manager = investigation_manager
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
        await _schedule_recovered_repository_clones(application)
        yield
    finally:
        await investigation_manager.shutdown()
        expiry_task.cancel()
        with suppress(asyncio.CancelledError):
            await expiry_task
        if clone_tasks:
            await asyncio.gather(*tuple(clone_tasks), return_exceptions=True)
        logger.info("session_expiry_task_stopped")


app = FastAPI(
    title="Codebase Investigation Agent",
    description="An AI agent that investigates GitHub repositories",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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


def clone_repository_for_session(
    session_id: UUID,
    github_url: str,
    owner_token: UUID | None = None,
) -> None:
    recovered_owner = owner_token is not None
    if not recovered_owner:
        owner_token = claim_repository_clone(session_id)
    if owner_token is None:
        logger.info(
            "session_repository_clone_claim_rejected session_id=%s",
            session_id,
        )
        return
    if recovered_owner and not renew_repository_clone_lease(session_id, owner_token):
        logger.info(
            "session_repository_recovered_clone_claim_expired session_id=%s",
            session_id,
        )
        return

    stop_renewal = Event()
    lease_lost = Event()

    def renew_lease_until_stopped() -> None:
        while not stop_renewal.wait(REPOSITORY_CLONE_LEASE_RENEW_INTERVAL_SECONDS):
            try:
                renewed = renew_repository_clone_lease(session_id, owner_token)
            except Exception as error:
                logger.error(
                    "session_repository_clone_lease_renewal_failed "
                    "session_id=%s error_type=%s",
                    session_id,
                    type(error).__name__,
                )
                lease_lost.set()
                return
            if not renewed:
                logger.warning(
                    "session_repository_clone_lease_rejected session_id=%s",
                    session_id,
                )
                lease_lost.set()
                return

    renewal_thread = Thread(
        target=renew_lease_until_stopped,
        name=f"repository-clone-lease-{session_id}",
        daemon=True,
    )
    renewal_thread.start()
    clone_error = None
    try:
        if recovered_owner:
            repository_path = clone_repository(github_url, force_clone=True)
        else:
            repository_path = clone_repository(github_url)
    except Exception as error:
        clone_error = error
    finally:
        stop_renewal.set()
        renewal_thread.join()

    if lease_lost.is_set():
        logger.warning(
            "session_repository_clone_result_discarded session_id=%s",
            session_id,
        )
        return

    if clone_error is not None:
        update_repository_status(
            session_id,
            RepositoryStatus.FAILED,
            owner_token=owner_token,
        )
        logger.error(
            "session_repository_clone_failed session_id=%s",
            session_id,
            exc_info=(type(clone_error), clone_error, clone_error.__traceback__),
        )
        return

    update_repository_status(
        session_id,
        RepositoryStatus.READY,
        repository_path,
        owner_token=owner_token,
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


@app.post("/api/v1/sessions/{session_id}/repository/retry", status_code=202)
def retry_session_repository_endpoint(
    session_id: UUID,
    background_tasks: BackgroundTasks,
):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.status.value != "ACTIVE":
        raise HTTPException(status_code=409, detail="Session is not active.")
    if session.repository_status != RepositoryStatus.FAILED:
        raise HTTPException(
            status_code=409,
            detail="Repository clone can only be retried when status is FAILED.",
        )

    owner_token = claim_failed_repository_clone(session_id)
    if owner_token is None:
        raise HTTPException(
            status_code=409,
            detail="Repository clone retry is no longer available.",
        )

    try:
        background_tasks.add_task(
            clone_repository_for_session,
            session_id,
            str(session.github_url),
            owner_token,
        )
    except Exception as error:
        try:
            update_repository_status(
                session_id,
                RepositoryStatus.FAILED,
                owner_token=owner_token,
            )
        except Exception:
            logger.exception(
                "session_repository_retry_schedule_rollback_failed "
                "session_id=%s",
                session_id,
            )
        logger.exception(
            "session_repository_retry_schedule_failed session_id=%s",
            session_id,
        )
        raise HTTPException(
            status_code=503,
            detail="Repository clone retry could not be scheduled.",
        ) from error

    return {
        "session_id": str(session_id),
        "repository_status": RepositoryStatus.CLONING.value,
        "message": "Repository clone retry accepted.",
    }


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

            manager = websocket.app.state.investigation_task_manager
            try:
                investigation_task = manager.submit(
                    turn_id=turn_id,
                    session_id=parsed_session_id,
                    lease_owner_token=lease_owner_token,
                    repository_path=current_session.local_repository_path,
                    question=question,
                    conversation_history=conversation_history,
                    conversation_summary=conversation_summary,
                )
            except Exception as error:
                await asyncio.to_thread(
                    persist_turn_failure, "FAILED", "investigation_schedule"
                )
                logger.error(
                    "websocket_investigation_schedule_failed "
                    "session_id=%s turn_id=%s error_type=%s",
                    parsed_session_id,
                    turn_id,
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
                continue

            try:
                # The lifespan-owned task survives cancellation of this handler.
                answer = await asyncio.shield(investigation_task)
            except asyncio.CancelledError:
                raise
            except TimeoutError as error:
                await _send_websocket_json(
                    websocket,
                    {"type": "error", "message": str(error)},
                    send_lock,
                    connection_closed,
                )
            except TurnCompletionError:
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
            except Exception as error:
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
                    "websocket_answer_ready session_id=%s turn_id=%s",
                    parsed_session_id,
                    turn_id,
                )
                await _send_websocket_json(
                    websocket,
                    {"type": "response", "answer": answer},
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
