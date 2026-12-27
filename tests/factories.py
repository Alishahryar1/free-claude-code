"""Observe real collaborator construction without accessing an owner's private state."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def capture_instances[T, **P](
    target: str, factory: Callable[P, T]
) -> Generator[list[T]]:
    instances: list[T] = []

    def create(*args: P.args, **kwargs: P.kwargs) -> T:
        instance = factory(*args, **kwargs)
        instances.append(instance)
        return instance

    with patch(target, create):
        yield instances
