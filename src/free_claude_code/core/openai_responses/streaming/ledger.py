"""Output ledger for OpenAI Responses streaming assembly."""

from free_claude_code.core.json_types import JsonObject

from .blocks import BlockState


class ResponsesOutputLedger:
    """Track active blocks and reserved output slots."""

    def __init__(self) -> None:
        self._output_slots: list[JsonObject | None] = []
        self._active_blocks: dict[int, BlockState] = {}

    def active_block(self, index: int) -> BlockState | None:
        return self._active_blocks.get(index)

    def set_active_block(self, state: BlockState) -> None:
        self._active_blocks[state.index] = state

    def pop_active_block(self, index: int) -> BlockState | None:
        return self._active_blocks.pop(index, None)

    def pop_active_blocks_by_output_order(self) -> list[BlockState]:
        states = sorted(
            self._active_blocks.values(), key=lambda state: state.output_index
        )
        self._active_blocks.clear()
        return states

    def reserve_output_slot(self) -> int:
        output_index = len(self._output_slots)
        self._output_slots.append(None)
        return output_index

    def commit_output(self, output_index: int, item: JsonObject) -> None:
        while output_index >= len(self._output_slots):
            self._output_slots.append(None)
        self._output_slots[output_index] = item

    def output(self) -> list[JsonObject]:
        return [item for item in self._output_slots if item is not None]
