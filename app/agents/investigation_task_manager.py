"""Lifespan-owned execution for accepted repository investigations."""

import asyncio
import logging
import time
from collections.abc import Callable
from uuid import UUID

from app.storage.session_store import ConversationTurnDispatchClaim

logger = logging.getLogger(__name__)


class TurnCompletionError(RuntimeError):
    """Raised when an investigation answer could not be committed."""


class InvestigationTaskManager:
    """Run accepted turns independently of the WebSocket that submitted them."""

    def __init__(
        self,
        claim_turn: Callable,
        investigator: Callable,
        complete_turn: Callable,
        fail_turn: Callable,
        summary_updater: Callable,
        timeout_seconds: float,
        shutdown_margin_seconds: float = 75,
        summary_timeout_seconds: float = 60,
    ) -> None:
        self._claim_turn = claim_turn
        self._investigator = investigator
        self._complete_turn = complete_turn
        self._fail_turn = fail_turn
        self._summary_updater = summary_updater
        self._timeout_seconds = timeout_seconds
        self._shutdown_timeout_seconds = timeout_seconds + shutdown_margin_seconds
        self._summary_timeout_seconds = summary_timeout_seconds
        self._tasks: dict[UUID, asyncio.Task[str]] = {}
        self._task_owners: dict[UUID, tuple[UUID, UUID]] = {}
        self._summary_tasks: set[asyncio.Task] = set()
        self._terminalization_tasks: set[asyncio.Future] = set()
        self._dispatch_started: set[UUID] = set()
        self._accepting = True

    @property
    def accepting(self) -> bool:
        return self._accepting

    @property
    def active_turn_ids(self) -> frozenset[UUID]:
        return frozenset(self._tasks)

    def submit(
        self,
        *,
        turn_id: UUID,
        session_id: UUID,
        lease_owner_token: UUID,
        repository_path: str,
        question: str,
        conversation_history: list[dict[str, object]],
        conversation_summary: dict[str, str | int] | None,
    ) -> asyncio.Future[str]:
        """Submit once and return a cancellation-isolated waiter for the task."""
        existing_task = self._tasks.get(turn_id)
        if existing_task is not None:
            return asyncio.shield(existing_task)
        if not self._accepting:
            raise RuntimeError("The investigation task manager is shutting down.")

        runner = self._dispatch_and_run(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=lease_owner_token,
            repository_path=repository_path,
            question=question,
            conversation_history=conversation_history,
            conversation_summary=conversation_summary,
        )
        try:
            task = asyncio.create_task(
                runner,
                name=f"investigation-turn-{turn_id}",
            )
        except Exception:
            runner.close()
            # Do not perform this fallback SQLite write on the event loop.
            # No dispatch claim has started, so the original owner is valid.
            try:
                loop = asyncio.get_running_loop()
                persistence_future = loop.run_in_executor(
                    None,
                    self._fail_turn,
                    session_id,
                    turn_id,
                    lease_owner_token,
                    "FAILED",
                )
            except Exception as scheduling_error:
                logger.error(
                    "investigation_task_creation_failure_persistence_failed "
                    "session_id=%s turn_id=%s error_type=%s",
                    session_id,
                    turn_id,
                    type(scheduling_error).__name__,
                )
                raise

            waiter = loop.create_future()
            self._terminalization_tasks.add(persistence_future)

            def finish_failed_task_creation(finished_future: asyncio.Future) -> None:
                self._terminalization_tasks.discard(finished_future)
                try:
                    finished_future.result()
                except BaseException as persistence_error:
                    logger.error(
                        "investigation_task_creation_failure_persistence_failed "
                        "session_id=%s turn_id=%s error_type=%s",
                        session_id,
                        turn_id,
                        type(persistence_error).__name__,
                    )
                if not waiter.done():
                    waiter.set_exception(
                        RuntimeError("Investigation task could not be created.")
                    )

            persistence_future.add_done_callback(finish_failed_task_creation)
            return waiter
        self._tasks[turn_id] = task
        self._task_owners[turn_id] = (session_id, lease_owner_token)
        task.add_done_callback(
            lambda finished_task, submitted_turn_id=turn_id: self._task_finished(
                submitted_turn_id, finished_task
            )
        )

        # Shield the public handle itself: cancellation before the inner task's
        # first event-loop turn must not cancel that task before its guard runs.
        return asyncio.shield(task)

    async def _dispatch_and_run(
        self,
        *,
        turn_id: UUID,
        session_id: UUID,
        lease_owner_token: UUID,
        repository_path: str,
        question: str,
        conversation_history: list[dict[str, object]],
        conversation_summary: dict[str, str | int] | None,
    ) -> str:
        """Claim in a worker thread, then execute only after the claim commits."""
        self._dispatch_started.add(turn_id)
        claim_task = asyncio.create_task(
            asyncio.to_thread(
                self._claim_turn, session_id, turn_id, lease_owner_token
            ),
            name=f"investigation-turn-dispatch-claim-{turn_id}",
        )
        cancellation_received = False
        claim_error: BaseException | None = None
        execution_owner_token: UUID | None = None
        rejection_reason: str | None = None
        caller_owns_rejected_turn = False

        # Shield the SQLite operation from task cancellation. A worker thread
        # cannot be stopped safely, so always observe its committed outcome.
        while not claim_task.done():
            try:
                execution_owner_token = await asyncio.shield(claim_task)
            except asyncio.CancelledError:
                cancellation_received = True
            except Exception as error:
                claim_error = error
                break

        if claim_error is None:
            try:
                claim_result = claim_task.result()
                if isinstance(claim_result, ConversationTurnDispatchClaim):
                    execution_owner_token = claim_result.execution_owner_token
                    if execution_owner_token is None:
                        rejection_reason = (
                            claim_result.rejection_reason or "UNKNOWN"
                        )
                        caller_owns_rejected_turn = claim_result.caller_owns_turn
                else:
                    # Keep simple injected claim functions usable in tests and
                    # small integrations; production storage returns the richer
                    # outcome above.
                    execution_owner_token = claim_result
            except BaseException as error:
                claim_error = error

        if claim_error is not None:
            if cancellation_received:
                await self._mark_failed(
                    session_id, turn_id, lease_owner_token, "FAILED"
                )
                raise asyncio.CancelledError
            await self._mark_failed(
                session_id, turn_id, lease_owner_token, "FAILED"
            )
            raise claim_error

        if rejection_reason is not None:
            if caller_owns_rejected_turn:
                await self._mark_failed(
                    session_id, turn_id, lease_owner_token, "FAILED"
                )
            if cancellation_received:
                raise asyncio.CancelledError
            raise RuntimeError(
                f"Conversation turn dispatch rejected: {rejection_reason}."
            )

        if execution_owner_token is None:
            raise RuntimeError(
                "Conversation turn is not pending, active, or owned by this request."
            )

        if cancellation_received:
            # The claim may have rotated the token while cancellation arrived.
            # Use the returned token so this owner can safely terminalize it.
            await self._mark_failed(
                session_id, turn_id, execution_owner_token, "FAILED"
            )
            raise asyncio.CancelledError

        return await self._run_turn(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=execution_owner_token,
            repository_path=repository_path,
            question=question,
            conversation_history=conversation_history,
            conversation_summary=conversation_summary,
        )

    async def _mark_failed(
        self,
        session_id: UUID,
        turn_id: UUID,
        lease_owner_token: UUID,
        status: str,
    ) -> None:
        persistence_task = asyncio.create_task(
            asyncio.to_thread(
                self._fail_turn,
                session_id,
                turn_id,
                lease_owner_token,
                status,
            ),
            name=f"investigation-turn-failure-{turn_id}",
        )
        cancellation_received = False
        while not persistence_task.done():
            try:
                await asyncio.shield(persistence_task)
            except asyncio.CancelledError:
                cancellation_received = True

        try:
            persistence_task.result()
        except Exception as persistence_error:
            logger.error(
                "investigation_turn_failure_persistence_failed "
                "session_id=%s turn_id=%s status=%s error_type=%s",
                session_id,
                turn_id,
                status,
                type(persistence_error).__name__,
            )
        if cancellation_received:
            raise asyncio.CancelledError

    async def _run_turn(
        self,
        *,
        turn_id: UUID,
        session_id: UUID,
        lease_owner_token: UUID,
        repository_path: str,
        question: str,
        conversation_history: list[dict[str, object]],
        conversation_summary: dict[str, str | int] | None,
    ) -> str:
        started_at = time.perf_counter()
        logger.info(
            "managed_investigation_started session_id=%s turn_id=%s "
            "history_message_count=%d",
            session_id,
            turn_id,
            len(conversation_history),
        )
        try:
            answer = await asyncio.to_thread(
                self._investigator,
                repository_path,
                question,
                deadline=time.monotonic() + self._timeout_seconds,
                conversation_history=conversation_history,
                conversation_summary=conversation_summary,
            )
        except asyncio.CancelledError:
            # The worker thread may continue, but only this coroutine can commit
            # its result. The owner-checked failure transition invalidates it.
            await self._mark_failed(session_id, turn_id, lease_owner_token, "FAILED")
            logger.warning(
                "managed_investigation_cancelled session_id=%s turn_id=%s",
                session_id,
                turn_id,
            )
            raise
        except TimeoutError:
            await self._mark_failed(
                session_id, turn_id, lease_owner_token, "TIMED_OUT"
            )
            logger.warning(
                "managed_investigation_timed_out session_id=%s turn_id=%s "
                "duration_ms=%.1f",
                session_id,
                turn_id,
                (time.perf_counter() - started_at) * 1000,
            )
            raise
        except Exception:
            await self._mark_failed(session_id, turn_id, lease_owner_token, "FAILED")
            logger.exception(
                "managed_investigation_failed session_id=%s turn_id=%s "
                "duration_ms=%.1f",
                session_id,
                turn_id,
                (time.perf_counter() - started_at) * 1000,
            )
            raise

        # Keep the SQLite completion transaction alive under repeated outer
        # cancellations so its committed outcome is always observed.
        completion_task = asyncio.create_task(
            asyncio.to_thread(
                self._complete_turn,
                session_id,
                turn_id,
                lease_owner_token,
                answer,
            ),
            name=f"investigation-turn-completion-{turn_id}",
        )
        cancellation_received = False
        while not completion_task.done():
            try:
                await asyncio.shield(completion_task)
            except asyncio.CancelledError:
                cancellation_received = True
            except Exception:
                # Inspect the completed task below so failure handling remains
                # identical whether or not cancellation also arrived.
                break

        try:
            completion_task.result()
        except (asyncio.CancelledError, Exception) as completion_error:
            await self._mark_failed(session_id, turn_id, lease_owner_token, "FAILED")
            if cancellation_received:
                logger.error(
                    "managed_investigation_completion_failed_after_cancellation "
                    "session_id=%s turn_id=%s error_type=%s",
                    session_id,
                    turn_id,
                    type(completion_error).__name__,
                )
                raise asyncio.CancelledError
            logger.error(
                "managed_investigation_completion_failed session_id=%s turn_id=%s "
                "error_type=%s",
                session_id,
                turn_id,
                type(completion_error).__name__,
            )
            raise TurnCompletionError(
                "Investigation answer could not be saved."
            ) from completion_error

        if cancellation_received:
            # Completion won its SQLite transaction before cancellation; keep
            # the correct COMPLETED status and let reconnect history recover it.
            raise asyncio.CancelledError

        logger.info(
            "managed_investigation_completed session_id=%s turn_id=%s "
            "duration_ms=%.1f",
            session_id,
            turn_id,
            (time.perf_counter() - started_at) * 1000,
        )
        return await self._update_summary_bounded(session_id, turn_id, answer)

    async def _update_summary_bounded(
        self, session_id: UUID, turn_id: UUID, answer: str
    ) -> str:
        summary_task = asyncio.create_task(
            asyncio.to_thread(self._summary_updater, session_id),
            name=f"conversation-summary-update-{session_id}-{turn_id}",
        )
        self._summary_tasks.add(summary_task)
        timed_out = False

        def consume_late_summary_result(finished_task: asyncio.Task) -> None:
            self._summary_tasks.discard(finished_task)
            if finished_task.cancelled():
                logger.warning(
                    "conversation_summary_worker_cancelled session_id=%s turn_id=%s",
                    session_id,
                    turn_id,
                )
                return
            error = finished_task.exception()
            if error is not None and timed_out:
                logger.warning(
                    "conversation_summary_worker_failed_after_timeout "
                    "session_id=%s turn_id=%s error_type=%s",
                    session_id,
                    turn_id,
                    type(error).__name__,
                )

        summary_task.add_done_callback(consume_late_summary_result)
        try:
            done, _ = await asyncio.wait(
                {summary_task}, timeout=self._summary_timeout_seconds
            )
            if summary_task not in done:
                timed_out = True
                logger.warning(
                    "conversation_summary_update_timed_out "
                    "session_id=%s turn_id=%s timeout_seconds=%.1f",
                    session_id,
                    turn_id,
                    self._summary_timeout_seconds,
                )
            else:
                summary_task.result()
        except asyncio.CancelledError:
            timed_out = True
            logger.warning(
                "conversation_summary_update_detached_after_cancellation "
                "session_id=%s turn_id=%s",
                session_id,
                turn_id,
            )
            raise
        except Exception as summary_error:
            logger.warning(
                "websocket_conversation_summary_update_failed "
                "session_id=%s turn_id=%s error_type=%s",
                session_id,
                turn_id,
                type(summary_error).__name__,
            )
        return answer

    def _task_finished(self, turn_id: UUID, task: asyncio.Task[str]) -> None:
        if self._tasks.get(turn_id) is task:
            self._tasks.pop(turn_id, None)
        dispatch_started = turn_id in self._dispatch_started
        self._dispatch_started.discard(turn_id)
        task_owner = self._task_owners.pop(turn_id, None)
        if task.cancelled():
            logger.error("managed_investigation_task_cancelled turn_id=%s", turn_id)
            if not dispatch_started and task_owner is not None:
                # A task can be cancelled before its coroutine gets its first
                # event-loop turn. In that case no dispatch claim ran, and the
                # original owner token can safely fail the accepted turn.
                session_id, owner_token = task_owner
                persistence_task = asyncio.create_task(
                    self._mark_failed(
                        session_id, turn_id, owner_token, "FAILED"
                    ),
                    name=f"investigation-prestart-cancellation-{turn_id}",
                )
                self._terminalization_tasks.add(persistence_task)
                persistence_task.add_done_callback(
                    self._terminalization_finished
                )
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "managed_investigation_task_finished_with_error "
                "turn_id=%s error_type=%s",
                turn_id,
                type(error).__name__,
            )

    def _terminalization_finished(self, task: asyncio.Task) -> None:
        self._terminalization_tasks.discard(task)
        if task.cancelled():
            logger.error("managed_turn_terminalization_cancelled")
        elif (error := task.exception()) is not None:
            logger.error(
                "managed_turn_terminalization_failed error_type=%s",
                type(error).__name__,
            )

    async def shutdown(self) -> None:
        """Stop submissions and drain/cancel manager tasks with terminalization."""
        self._accepting = False
        active_tasks = tuple(self._tasks.values())
        if active_tasks:
            _, pending_tasks = await asyncio.wait(
                active_tasks,
                timeout=self._shutdown_timeout_seconds,
            )
            if pending_tasks:
                logger.error(
                    "managed_investigation_shutdown_deadline_exceeded "
                    "pending_task_count=%d timeout_seconds=%.1f",
                    len(pending_tasks),
                    self._shutdown_timeout_seconds,
                )
                # The manager coroutine is cancelled and terminalizes the turn.
                # Its investigator thread can continue, but cannot commit. A
                # completion transaction is drained before cancellation exits.
                for task in pending_tasks:
                    task.cancel()
                await asyncio.gather(*pending_tasks, return_exceptions=True)

        # Summary workers are noncritical once the answer is COMPLETED. Wait a
        # final bounded period; do not cancel their threads if still running.
        summary_tasks = tuple(self._summary_tasks)
        if summary_tasks:
            _, pending_summaries = await asyncio.wait(
                summary_tasks,
                timeout=self._summary_timeout_seconds,
            )
            if pending_summaries:
                logger.error(
                    "managed_summary_shutdown_deadline_exceeded "
                    "pending_task_count=%d timeout_seconds=%.1f",
                    len(pending_summaries),
                    self._summary_timeout_seconds,
                )

        terminalization_tasks = tuple(self._terminalization_tasks)
        if terminalization_tasks:
            await asyncio.gather(*terminalization_tasks, return_exceptions=True)
