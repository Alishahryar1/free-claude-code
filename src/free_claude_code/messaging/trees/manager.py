"""Public facade for atomic messaging tree aggregates."""

import asyncio
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

from free_claude_code.core.text import text_or

if TYPE_CHECKING:
    from .ports import MessagingStore

from loguru import logger

from ..models import IncomingMessage, MessageScope
from .identity import TreeIdentity
from .node import MessageNode, MessageState
from .ports import MessagingStorageError
from .processor import (
    CancelledTask,
    NodeProcessor,
    NodeStartedCallback,
    QueueUpdateCallback,
    TreeQueueProcessor,
)
from .repository import TreeRepository
from .runtime import MessageTree
from .snapshot import ConversationSnapshot, TreeSnapshot
from .transaction import TreeTransaction
from .transitions import (
    AdmissionRejection,
    CancellationEffect,
    CancellationReason,
    CancellationResult,
    CancellationUiOwner,
    FailureResult,
    MessageSubtreeRemovalResult,
    NodeClaim,
    NodeUiTarget,
    NodeView,
    QueueDecision,
    ReplyTarget,
    TreeCancellation,
)

CANCEL_TASK_DRAIN_TIMEOUT_S = 5.0


async def _finish_transition[T](awaitable: Coroutine[object, None, T]) -> T:
    """Deliver a transition result even if its caller is cancelled mid-commit."""
    task = asyncio.create_task(awaitable)
    current = asyncio.current_task()
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()
            if current is not None:
                while current.cancelling() != 0:
                    _ = current.uncancel()


async def _drain_cancelled_tasks(tasks: list[asyncio.Task[None]]) -> None:
    """Wait briefly for cancelled claims to finish aggregate cleanup."""
    if len(tasks) == 0:
        return
    done, pending = await asyncio.wait(
        set(tasks),
        timeout=CANCEL_TASK_DRAIN_TIMEOUT_S,
    )
    if len(pending) > 0:
        logger.warning(
            "Timed out waiting for {} cancelled messaging task(s) to finish cleanup",
            len(pending),
        )
    for task in done:
        if task.cancelled():
            continue
        try:
            task.result()
        except Exception as exc:
            logger.debug(
                "Cancelled messaging task finished with {}", type(exc).__name__
            )


class TreeQueueManager:
    """Locate aggregates and coordinate tasks without exposing mutable trees."""

    def __init__(
        self,
        node_processor: NodeProcessor,
        *,
        store: MessagingStore,
        queue_update_callback: QueueUpdateCallback | None = None,
        node_started_callback: NodeStartedCallback | None = None,
        unexpected_failure_callback: Callable[[FailureResult], None] | None = None,
        log_messaging_error_details: bool = False,
        _repository: TreeRepository | None = None,
        _restored_snapshot: ConversationSnapshot | None = None,
        _restored_stale_targets: tuple[NodeUiTarget, ...] = (),
    ) -> None:
        self._store = store
        self._repository = _repository if _repository is not None else TreeRepository()
        self._lock = asyncio.Lock()
        self._interrupted: dict[MessageTree, tuple[NodeUiTarget, ...]] = {}
        self._closing = False
        self._processor = TreeQueueProcessor(
            node_processor,
            claim_failure_callback=self._handle_processor_failure,
            claim_finished_callback=self._finish_claim,
            queue_update_callback=queue_update_callback,
            node_started_callback=node_started_callback,
            log_messaging_error_details=log_messaging_error_details,
        )
        self._restored_snapshot = _restored_snapshot
        self._restored_stale_targets = _restored_stale_targets
        self._unexpected_failure_callback = unexpected_failure_callback
        logger.info("TreeQueueManager initialized")

    @asynccontextmanager
    async def _transaction(
        self, *, worker: NodeClaim | None = None, allow_closing: bool = False
    ) -> AsyncGenerator[TreeTransaction]:
        async with self._lock:
            if self._closing and worker is None and not allow_closing:
                raise RuntimeError("Messaging is shutting down")
            transaction = TreeTransaction(self._repository, self._store)
            try:
                yield transaction
                await transaction.commit()
            except BaseException as exc:
                await transaction.rollback()
                if isinstance(exc, MessagingStorageError) and worker is not None:
                    tree = self._repository.get_tree(worker.identity)
                    if tree is not None and await tree.owns_claim(worker.claim_id):
                        _ = self._interrupted.setdefault(
                            tree, await tree.runnable_targets()
                        )
                raise
            else:
                for tree in transaction.release_interruptions:
                    _ = self._interrupted.pop(tree, None)

    async def _prepare_admission(
        self, transaction: TreeTransaction, tree: MessageTree
    ) -> None:
        transaction.watch(tree)
        if tree not in self._interrupted:
            return
        if self._processor.owns_tree(tree):
            raise MessagingStorageError(
                "This conversation is cleaning up after a storage failure. Try again shortly."
            )
        await tree.cancel_all()
        transaction.release_interruptions.add(tree)

    @property
    def restored_snapshot(self) -> ConversationSnapshot | None:
        return self._restored_snapshot

    @property
    def restored_stale_targets(self) -> tuple[NodeUiTarget, ...]:
        return self._restored_stale_targets

    async def admit(
        self,
        incoming: IncomingMessage,
        status_message_id: str,
        *,
        parent_reference_id: str | None = None,
    ) -> QueueDecision:
        """Publish one admission before its processor can begin."""
        node_id = incoming.message_id
        scope = incoming.scope
        prompt = text_or(incoming.text, "")
        image_path = incoming.image_path
        decision: QueueDecision | None = None
        tree: MessageTree | None = None
        async with self._transaction() as transaction:
            duplicate_tree = self._repository.get_tree_for_reference(scope, node_id)
            if duplicate_tree is None:
                duplicate_tree = self._repository.get_tree_for_reference(
                    scope,
                    status_message_id,
                )
            if duplicate_tree is not None:
                await self._prepare_admission(transaction, duplicate_tree)
                decision = await duplicate_tree.enqueue_or_claim(node_id)
                if (
                    decision.claim is None
                    and not decision.accepted
                    and image_path is not None
                ):
                    with suppress(OSError):
                        image_path.unlink(missing_ok=True)
                return decision

            tree = None
            resolved_parent: ReplyTarget | None = None
            if parent_reference_id is not None:
                tree = self._repository.get_tree_for_reference(
                    scope, parent_reference_id
                )
                if tree is not None:
                    resolved_parent = await tree.resolve_reply(parent_reference_id)

                if tree is None or resolved_parent is None:
                    if image_path is not None:
                        with suppress(OSError):
                            image_path.unlink(missing_ok=True)
                    return QueueDecision(
                        claim=None,
                        position=None,
                        snapshot=None,
                        rejection=AdmissionRejection.PARENT_REMOVED,
                    )

            if tree is not None and resolved_parent is not None:
                await self._prepare_admission(transaction, tree)
                decision = await tree.add_and_enqueue(
                    node_id,
                    scope,
                    prompt,
                    status_message_id,
                    resolved_parent.node_id,
                    resolved_parent.reference_id,
                    image_path=image_path,
                )
                self._repository.register_node(
                    identity=tree.identity,
                    node_id=node_id,
                    status_message_id=status_message_id,
                )
                logger.info("Added node {} to tree {}", node_id, tree.identity)
            else:
                root = MessageNode(
                    node_id=node_id,
                    scope=scope,
                    prompt=prompt,
                    status_message_id=status_message_id,
                    image_path=image_path,
                    state=MessageState.PENDING,
                )
                tree = MessageTree(root)
                transaction.inserted(tree.identity)
                decision = await tree.enqueue_or_claim(node_id)
                self._repository.add_tree(
                    tree,
                    node_id=node_id,
                    status_message_id=status_message_id,
                )
                logger.info("Created new tree {}", tree.identity)

            if (
                decision is not None
                and decision.claim is None
                and not decision.accepted
                and image_path is not None
            ):
                with suppress(OSError):
                    image_path.unlink(missing_ok=True)

        if decision is not None and decision.accepted:
            # The transaction committed. Transfer ownership before returning
            # to the caller, which may already be awaiting cancellation.
            incoming.image_path = None

        if decision is not None and decision.claim is not None and tree is not None:
            try:
                self._processor.launch(tree, decision.claim)
            except Exception:
                if image_path is not None:
                    with suppress(OSError):
                        image_path.unlink(missing_ok=True)
                raise
        if decision is not None:
            return decision
        return QueueDecision(
            claim=None,
            position=None,
            snapshot=None,
            rejection=AdmissionRejection.DUPLICATE,
        )

    async def resolve_reply(
        self,
        scope: MessageScope,
        reference_id: str,
    ) -> ReplyTarget | None:
        """Resolve a scoped node or status-message reference."""
        async with self._lock:
            tree = self._repository.get_tree_for_reference(scope, reference_id)
            return await tree.resolve_reply(reference_id) if tree is not None else None

    async def resolve_node_id(
        self,
        scope: MessageScope,
        reference_id: str,
    ) -> str | None:
        target = await self.resolve_reply(scope, reference_id)
        return target.node_id if target is not None else None

    async def get_node(
        self,
        scope: MessageScope,
        reference_id: str,
    ) -> NodeView | None:
        """Return an immutable node read model."""
        async with self._lock:
            tree = self._repository.get_tree_for_reference(scope, reference_id)
            if tree is None:
                return None
            target = await tree.resolve_reply(reference_id)
            return await tree.node_view(target.node_id) if target is not None else None

    async def record_session(
        self,
        claim: NodeClaim,
        session_id: str,
    ) -> TreeSnapshot | None:
        async with self._transaction(worker=claim) as transaction:
            tree = self._repository.get_tree(claim.identity)
            if self._closing or tree in self._interrupted:
                return None
            transaction.watch(tree)
            return (
                await tree.record_session(claim.claim_id, session_id)
                if tree is not None
                else None
            )

    async def complete_claim(
        self,
        claim: NodeClaim,
        session_id: str | None,
    ) -> TreeSnapshot | None:
        async with self._transaction(worker=claim) as transaction:
            tree = self._repository.get_tree(claim.identity)
            if self._closing or tree in self._interrupted:
                return None
            transaction.watch(tree)
            return (
                await tree.complete_claim(claim.claim_id, session_id)
                if tree is not None
                else None
            )

    async def fail_claim(
        self,
        claim: NodeClaim,
        *,
        propagate: bool = True,
    ) -> FailureResult:
        return await self._fail_claim(claim, propagate=propagate)

    async def _fail_claim(
        self,
        claim: NodeClaim,
        *,
        propagate: bool,
    ) -> FailureResult:
        async with self._transaction(worker=claim) as transaction:
            tree = self._repository.get_tree(claim.identity)
            if self._closing or tree in self._interrupted:
                return FailureResult(affected=(), queue_update=None, snapshot=None)
            transaction.watch(tree)
            result = (
                await tree.fail_claim(
                    claim.claim_id,
                    propagate=propagate,
                )
                if tree is not None
                else FailureResult(affected=(), queue_update=None, snapshot=None)
            )
        for path in result.files_to_delete:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        if result.queue_update is not None:
            await self._processor.notify_queue_updated(result.queue_update)
        return result

    async def _handle_processor_failure(
        self,
        claim: NodeClaim,
    ) -> None:
        """Route an escaped runner failure through manager-owned effects."""
        result = await self._fail_claim(claim, propagate=True)
        self._notify_failure(result)

    def _notify_failure(self, result: FailureResult) -> None:
        if self._unexpected_failure_callback is None:
            return
        try:
            self._unexpected_failure_callback(result)
        except Exception as exc:
            logger.warning(
                "Unexpected messaging failure callback failed: {}",
                type(exc).__name__,
            )

    async def _finish_claim(self, tree: MessageTree, claim: NodeClaim) -> None:
        """Serialize successor task publication with aggregate detachment."""
        tree_is_published = False
        try:
            async with self._transaction(worker=claim) as transaction:
                if self._closing or tree in self._interrupted:
                    targets = await self._retire_interrupted(tree, claim)
                    completion = None
                else:
                    tree_is_published = (
                        self._repository.get_tree(claim.identity) is tree
                    )
                    if tree_is_published:
                        transaction.watch(tree)
                    completion = await tree.finish_and_claim_next(claim.claim_id)
                    targets = ()
        except MessagingStorageError:
            async with self._lock:
                targets = await self._retire_interrupted(tree, claim)
            completion = None

        if len(targets) > 0:
            self._notify_failure(
                FailureResult(
                    affected=targets,
                    queue_update=(),
                    snapshot=None,
                    message="Messaging history could not be saved. This conversation was interrupted.",
                )
            )

        if (
            completion is not None
            and tree_is_published
            and completion.next_claim is not None
        ):
            self._processor.launch(
                tree,
                completion.next_claim,
                announce_started=True,
                queue=completion.queue,
            )

    async def _retire_interrupted(
        self, tree: MessageTree, claim: NodeClaim
    ) -> tuple[NodeUiTarget, ...]:
        """Called under the manager lock, after any intervening stop or clear."""
        for path in await tree.retire_claim(claim.claim_id):
            with suppress(OSError):
                path.unlink(missing_ok=True)
        current = set(await tree.runnable_targets())
        targets = tuple(
            target for target in self._interrupted.get(tree, ()) if target in current
        )
        if tree in self._interrupted:
            self._interrupted[tree] = ()
        return targets

    @staticmethod
    def _external_effects(
        transition: TreeCancellation,
        cancelled_task: CancelledTask | None,
    ) -> tuple[CancellationEffect, ...]:
        active_node_id = (
            transition.active_claim.node.node_id
            if transition.active_claim is not None
            else None
        )
        return tuple(
            CancellationEffect(
                node=node,
                ui_owner=(
                    CancellationUiOwner.RUNNER
                    if node.node_id == active_node_id
                    and cancelled_task is not None
                    and cancelled_task.runner_started
                    else CancellationUiOwner.WORKFLOW
                ),
            )
            for node in transition.nodes
        )

    async def _current_snapshot(
        self,
        identity: TreeIdentity,
        expected_tree: MessageTree,
    ) -> TreeSnapshot | None:
        async with self._lock:
            tree = self._repository.get_tree(identity)
            if tree is not expected_tree:
                return None
            return await tree.snapshot()

    async def cancel_node(
        self,
        scope: MessageScope,
        node_id: str,
        *,
        reason: CancellationReason | None = None,
    ) -> CancellationResult:
        return await _finish_transition(self._cancel_node(scope, node_id, reason))

    async def _cancel_node(
        self,
        scope: MessageScope,
        node_id: str,
        reason: CancellationReason | None,
    ) -> CancellationResult:
        async with self._transaction() as transaction:
            tree = self._repository.get_tree_for_reference(scope, node_id)
            if tree is None:
                return CancellationResult()
            target = await tree.resolve_reply(node_id)
            if target is None:
                return CancellationResult()
            transaction.watch(tree)
            transition = await tree.cancel_node(target.node_id)
        for path in transition.files_to_delete:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        cancelled_task = (
            self._processor.cancel(transition.active_claim, reason)
            if transition.active_claim is not None
            else None
        )

        if transition.queue_update is not None:
            await self._processor.notify_queue_updated(transition.queue_update)
        if cancelled_task is not None:
            await _drain_cancelled_tasks([cancelled_task.task])
        snapshot = await self._current_snapshot(tree.identity, tree)
        return CancellationResult(
            effects=self._external_effects(transition, cancelled_task),
            snapshots=(snapshot,) if snapshot is not None else (),
        )

    async def cancel_all(
        self,
        *,
        reason: CancellationReason | None = None,
        on_committed: Callable[[], None] | None = None,
    ) -> CancellationResult:
        """Publish the synchronous commit receipt before cancellation effects."""
        return await _finish_transition(self._cancel_all(reason, on_committed))

    async def _cancel_all(
        self, reason: CancellationReason | None, on_committed: Callable[[], None] | None
    ) -> CancellationResult:
        transitions: list[TreeCancellation] = []
        async with self._transaction() as transaction:
            for tree in self._repository.trees():
                transaction.watch(tree)
                transitions.append(await tree.cancel_all())
        # Delete queued image files only after commit succeeds.
        for transition in transitions:
            for path in transition.files_to_delete:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
        if on_committed is not None:
            on_committed()
        return await self._cancel_committed(transitions, reason)

    async def _cancel_committed(
        self, transitions: list[TreeCancellation], reason: CancellationReason | None
    ) -> CancellationResult:
        effects: list[CancellationEffect] = []
        tasks: list[asyncio.Task[None]] = []
        for transition in transitions:
            cancelled = (
                self._processor.cancel(transition.active_claim, reason)
                if transition.active_claim is not None
                else None
            )
            effects.extend(self._external_effects(transition, cancelled))
            if cancelled is not None:
                tasks.append(cancelled.task)
        for transition in transitions:
            if transition.queue_update is not None:
                await self._processor.notify_queue_updated(transition.queue_update)
        await _drain_cancelled_tasks(tasks)
        return CancellationResult(effects=tuple(effects))

    async def clear_scope(
        self,
        scope: MessageScope,
        *,
        reason: CancellationReason | None = None,
        on_committed: Callable[[], None] | None = None,
    ) -> CancellationResult:
        """Commit detachment and its receipt before draining active tasks."""
        return await _finish_transition(self._clear_scope(scope, reason, on_committed))

    async def _clear_scope(
        self,
        scope: MessageScope,
        reason: CancellationReason | None,
        on_committed: Callable[[], None] | None,
    ) -> CancellationResult:
        transitions: list[TreeCancellation] = []
        async with self._transaction() as transaction:
            transaction.clear_scope = scope
            for tree in self._repository.trees():
                if tree.identity.scope != scope:
                    continue
                transaction.watch(tree)
                transitions.append(await tree.cancel_all())
                self._repository.remove_tree(tree.identity)
                transaction.release_interruptions.add(tree)
        # Delete queued image files only after commit succeeds.
        for transition in transitions:
            for path in transition.files_to_delete:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
        if on_committed is not None:
            on_committed()
        return await self._cancel_committed(transitions, reason)

    async def remove_message_subtree(
        self,
        scope: MessageScope,
        reference_id: str,
        *,
        reason: CancellationReason | None = None,
    ) -> MessageSubtreeRemovalResult:
        """Atomically cancel, detach, and unindex one literal reply subtree."""
        return await _finish_transition(
            self._remove_message_subtree(scope, reference_id, reason)
        )

    async def _remove_message_subtree(
        self,
        scope: MessageScope,
        reference_id: str,
        reason: CancellationReason | None,
    ) -> MessageSubtreeRemovalResult:
        async with self._transaction() as transaction:
            tree = self._repository.get_tree_for_reference(scope, reference_id)
            if tree is None:
                return MessageSubtreeRemovalResult(
                    cancellation=CancellationResult(),
                    removed_tree_identity=None,
                    delete_message_ids=frozenset(),
                    tree_matched=False,
                )
            target = await tree.resolve_reply(reference_id)
            if target is None:
                return MessageSubtreeRemovalResult(
                    cancellation=CancellationResult(),
                    removed_tree_identity=None,
                    delete_message_ids=frozenset(),
                    tree_matched=False,
                )
            identity = tree.identity
            transaction.watch(tree)
            transition = await tree.remove_message_subtree(target.reference_id)
            lookup_ids = set(transition.removed_message_ids)
            if transition.removed_entire_tree:
                self._repository.remove_tree(identity)
                transaction.release_interruptions.add(tree)
            else:
                self._repository.unregister_references(identity, lookup_ids)
        # Delete queued image files only after commit succeeds.
        for path in transition.cancellation.files_to_delete:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        cancelled_task = (
            self._processor.cancel(transition.cancellation.active_claim, reason)
            if transition.cancellation.active_claim is not None
            else None
        )

        if transition.cancellation.queue_update is not None:
            await self._processor.notify_queue_updated(
                transition.cancellation.queue_update
            )
        if cancelled_task is not None:
            await _drain_cancelled_tasks([cancelled_task.task])
        snapshot = (
            None
            if transition.removed_entire_tree
            else await self._current_snapshot(identity, tree)
        )
        cancellation = CancellationResult(
            effects=self._external_effects(
                transition.cancellation,
                cancelled_task,
            ),
            snapshots=(snapshot,) if snapshot is not None else (),
        )
        return MessageSubtreeRemovalResult(
            cancellation=cancellation,
            removed_tree_identity=(
                identity if transition.removed_entire_tree else None
            ),
            delete_message_ids=transition.removed_message_ids,
            tree_matched=True,
        )

    def get_tree_count(self) -> int:
        return self._repository.tree_count()

    def task_count(self) -> int:
        return self._processor.task_count()

    async def shutdown(self) -> CancellationResult:
        """Stop execution even when saving its interruption fails."""
        transitions: list[TreeCancellation] = []
        try:
            async with self._transaction(allow_closing=True) as transaction:
                if self._closing:
                    return CancellationResult()
                self._closing = True
                for tree in self._repository.trees():
                    transaction.watch(tree)
                    transitions.append(await tree.cancel_all())
        except MessagingStorageError:
            logger.warning("Messaging shutdown could not save interrupted state")
        finally:
            # Shutdown closes admission and stops all execution even if the
            # store rejects the final write. No queued image will run.
            for transition in transitions:
                for path in transition.files_to_delete:
                    with suppress(OSError):
                        path.unlink(missing_ok=True)
            cancelled = self._processor.cancel_all(CancellationReason.STOP)
        return CancellationResult(
            effects=tuple(
                effect
                for transition in transitions
                for effect in self._external_effects(
                    transition,
                    cancelled.get(transition.active_claim.claim_id)
                    if transition.active_claim is not None
                    else None,
                )
            )
        )

    async def wait_idle(self) -> None:
        """Wait until every processor-owned claim has finished cleanup."""
        await self._processor.wait_idle()

    async def get_message_ids_for_chat(self, platform: str, chat_id: str) -> set[str]:
        async with self._lock:
            message_ids: set[str] = set()
            for tree in self._repository.trees():
                message_ids.update(await tree.message_ids_for_chat(platform, chat_id))
            return message_ids

    async def snapshot(self) -> ConversationSnapshot:
        async with self._lock:
            trees: dict[TreeIdentity, TreeSnapshot] = {}
            for tree in self._repository.trees():
                trees[tree.identity] = await tree.snapshot()
            return ConversationSnapshot(trees=trees)

    @classmethod
    def from_snapshot(
        cls,
        snapshot: ConversationSnapshot,
        node_processor: NodeProcessor,
        *,
        store: MessagingStore,
        queue_update_callback: QueueUpdateCallback | None = None,
        node_started_callback: NodeStartedCallback | None = None,
        unexpected_failure_callback: Callable[[FailureResult], None] | None = None,
        log_messaging_error_details: bool = False,
    ) -> TreeQueueManager:
        repository, normalized, stale_targets = TreeRepository.from_snapshot(snapshot)
        return cls(
            node_processor,
            store=store,
            queue_update_callback=queue_update_callback,
            node_started_callback=node_started_callback,
            unexpected_failure_callback=unexpected_failure_callback,
            log_messaging_error_details=log_messaging_error_details,
            _repository=repository,
            _restored_snapshot=normalized,
            _restored_stale_targets=stale_targets,
        )


__all__ = ["TreeQueueManager"]
