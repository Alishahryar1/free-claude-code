"""Model Studio chat transport with native DashScope model discovery."""

from collections.abc import Mapping, Sequence
from typing import TypeGuard, override
from urllib.parse import urljoin

from openai import AsyncOpenAI

from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.json_types import is_wire_list, is_wire_mapping
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderOperationKind,
)
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    OpenAIModelListing,
)

_CHAT_CAPABILITIES = frozenset({"TG", "Reasoning", "VU", "Multimodal-Omni"})

_PROFILE = OpenAIChatProfile(
    OpenAIChatRequestPolicy(
        provider_name="ALIBABA_CLOUD",
        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    ),
    # Model Studio hosts several model families with different thinking controls.
    NO_REASONING,
    model_listing=OpenAIModelListing(
        id_field="model",
        required_sequence_items=(("features", "function-calling"),),
        thinking_sequence_path=("capabilities",),
        thinking_tag="Reasoning",
        input_modalities_path=("input_modalities",),
        context_window_tokens_path=("model_info", "context_window"),
        max_output_tokens_path=("model_info", "max_output_tokens"),
    ),
)


class AlibabaCloudProvider(OpenAIChatProvider):
    """Reuse Chat Completions while adapting the paginated model catalog."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        super().__init__(
            config,
            profile=_PROFILE,
            admission=admission,
            history_cache=history_cache,
            client=client,
        )

    @override
    async def _list_models_payload(self) -> object:
        # An absolute URL avoids the OpenAI SDK appending to /compatible-mode/v1.
        url = urljoin(self._base_url, "/api/v1/models")
        models: list[dict[object, object]] = []
        seen_ids: set[str] = set()
        expected_total: int | None = None
        for page in range(1, 101):
            params = {
                "page_no": page,
                "page_size": 100,
                "features": "function-calling",
                "supports": "inference",
            }
            payload = await self._admission.start_execution(model=None).run_call(
                lambda params=params: self._client.get(
                    url, cast_to=object, options={"params": params}
                ),
                operation_kind=ProviderOperationKind.MODEL_DISCOVERY,
                provider_failure_override=self._behavior.failure_override,
            )
            if not is_wire_mapping(payload) or payload.get("success") is not True:
                raise ModelListResponseError("ALIBABA_CLOUD model discovery failed")
            output = payload.get("output")
            if not is_wire_mapping(output):
                raise ModelListResponseError(
                    "ALIBABA_CLOUD model-list output is missing"
                )
            total = output.get("total")
            items = output.get("models")
            if (
                type(total) is not int
                or total < 0
                or type(output.get("page_no")) is not int
                or output["page_no"] != page
                or (expected_total is not None and total != expected_total)
                or not _model_rows(items)
                or len(seen_ids) + len(items) > total
            ):
                raise ModelListResponseError(
                    "ALIBABA_CLOUD model-list page is malformed"
                )
            expected_total = total
            for item in items:
                model_id = item.get("model")
                if not isinstance(model_id, str) or model_id.strip() == "":
                    raise ModelListResponseError(
                        "ALIBABA_CLOUD model-list item is missing its model id"
                    )
                if model_id in seen_ids:
                    raise ModelListResponseError(
                        "ALIBABA_CLOUD model-list contains duplicate model ids"
                    )
                seen_ids.add(model_id)
                # Count all catalog entries before selecting our HTTP chat subset.
                capabilities = item.get("capabilities")
                if (
                    not _string_list(capabilities)
                    or _CHAT_CAPABILITIES.isdisjoint(capabilities)
                    or any(value.startswith("Realtime-") for value in capabilities)
                ):
                    continue
                metadata = item.get("inference_metadata")
                modalities = (
                    metadata.get("request_modality")
                    if is_wire_mapping(metadata)
                    else None
                )
                models.append(
                    {
                        **item,
                        "input_modalities": [value.lower() for value in modalities]
                        if _string_list(modalities)
                        else None,
                    }
                )
            if len(seen_ids) == total:
                return {"data": models}
        raise ModelListResponseError(
            "ALIBABA_CLOUD model-list pagination exceeded 100 pages"
        )


def _model_rows(value: object) -> TypeGuard[Sequence[Mapping[object, object]]]:
    return (
        is_wire_list(value)
        and len(value) > 0
        and all(is_wire_mapping(item) for item in value)
    )


def _string_list(value: object) -> TypeGuard[Sequence[str]]:
    return is_wire_list(value) and all(isinstance(item, str) for item in value)
