import json

import pytest
from pydantic import ValidationError

from free_claude_code.api.routes import editor_profile
from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.routing import ModelRouter
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings


def test_editor_profile_overrides_model_and_default_effort() -> None:
    model = "nvidia_nim/vendor/coder"
    settings = Settings.model_validate(
        {
            "EDITOR_MODEL_PROFILES": json.dumps(
                {"opencode": {"model": model, "reasoning_effort": "high"}}
            )
        }
    )

    routed_settings, routed_model = editor_profile(
        settings, {"x-fcc-editor-profile": "opencode"}
    )

    assert routed_model == model
    assert routed_settings.reasoning_policy is ReasoningPreference.HIGH
    route = ModelRouter(routed_settings).resolve(routed_model)
    assert route.primary.provider_model_ref == model
    assert route.reasoning_preference is ReasoningPreference.HIGH


def test_unprofiled_requests_keep_existing_settings() -> None:
    settings = Settings()

    routed_settings, routed_model = editor_profile(settings, {})

    assert routed_settings is settings
    assert routed_model is None


def test_unknown_editor_profile_is_rejected() -> None:
    settings = Settings(
        EDITOR_MODEL_PROFILES='{"opencode":{"model":"nvidia_nim/test"}}'
    )

    with pytest.raises(InvalidRequestError, match="Unknown FCC editor"):
        _ = editor_profile(settings, {"x-fcc-editor-profile": "other"})


@pytest.mark.parametrize(
    "value",
    [
        "not-json",
        '{"OpenCode":{"model":"nvidia_nim/test"}}',
        '{"opencode":{"model":"no-provider-prefix"}}',
        '{"opencode":{"model":"nvidia_nim/test","reasoning_effort":"inherit"}}',
        '{"opencode":{"model":"nvidia_nim/test","token":"secret"}}',
    ],
)
def test_editor_model_profiles_reject_invalid_configuration(value: str) -> None:
    with pytest.raises(ValidationError):
        _ = Settings.model_validate({"EDITOR_MODEL_PROFILES": value})
