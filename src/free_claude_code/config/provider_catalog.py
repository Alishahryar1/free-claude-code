"""Neutral provider catalog: IDs, credentials, defaults, proxy and capability metadata.

Adapter factories live in :mod:`providers.runtime.factory`; this module stays free of
provider implementation imports (see contract tests).
"""

from dataclasses import dataclass
from enum import StrEnum

# Default upstream base URLs are owned here with the provider catalog.
NVIDIA_NIM_DEFAULT_BASE = "https://integrate.api.nvidia.com/v1"
# Moonshot Kimi OpenAI-compatible Chat Completions API.
KIMI_DEFAULT_BASE = "https://api.moonshot.ai/v1"
# Kimi Code subscription OpenAI-compatible Chat Completions API.
KIMI_CODE_DEFAULT_BASE = "https://api.kimi.com/coding/v1"
WAFER_DEFAULT_BASE = "https://pass.wafer.ai/v1"
MINIMAX_DEFAULT_BASE = "https://api.minimax.io/v1"
# DeepSeek Chat Completions API; cache usage is reported on this endpoint.
DEEPSEEK_DEFAULT_BASE = "https://api.deepseek.com"
FIREWORKS_DEFAULT_BASE = "https://api.fireworks.ai/inference/v1"
NOVITA_DEFAULT_BASE = "https://api.novita.ai/openai/v1"
# Cloudflare account-scoped AI REST root; provider appends /accounts/{id}/ai/v1.
CLOUDFLARE_AI_REST_ROOT = "https://api.cloudflare.com/client/v4"
OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"
MISTRAL_DEFAULT_BASE = "https://api.mistral.ai/v1"
# Codestral IDE/personal endpoint (distinct from La Plateforme ``api.mistral.ai`` keys).
CODESTRAL_DEFAULT_BASE = "https://codestral.mistral.ai/v1"
LMSTUDIO_DEFAULT_BASE = "http://localhost:1234/v1"
LLAMACPP_DEFAULT_BASE = "http://localhost:8080/v1"
OLLAMA_DEFAULT_BASE = "http://localhost:11434"
OLLAMA_CLOUD_DEFAULT_BASE = "https://ollama.com/v1"
OPENCODE_ZEN_DEFAULT_BASE = "https://opencode.ai/zen/v1"
OPENCODE_GO_DEFAULT_BASE = "https://opencode.ai/zen/go/v1"
VERCEL_AI_GATEWAY_DEFAULT_BASE = "https://ai-gateway.vercel.sh/v1"
# Amazon Bedrock Mantle OpenAI-compatible endpoint. The base URL remains
# configurable because API keys and model availability are region-scoped.
BEDROCK_DEFAULT_BASE = "https://bedrock-mantle.us-east-1.api.aws/v1"
HUGGINGFACE_DEFAULT_BASE = "https://router.huggingface.co/v1"
COHERE_DEFAULT_BASE = "https://api.cohere.ai/compatibility/v1"
# Z.ai OpenAI-compatible Chat Completions APIs. The endpoint selects billing.
ZAI_CODING_DEFAULT_BASE = "https://api.z.ai/api/coding/paas/v4"
ZAI_API_DEFAULT_BASE = "https://api.z.ai/api/paas/v4"
# Google AI Studio Gemini API OpenAI-compat layer (not Vertex AI).
GEMINI_DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta/"
# Vertex AI API root. The provider owns project/location endpoint composition.
VERTEX_AI_API_ROOT = "https://aiplatform.googleapis.com"
GROQ_DEFAULT_BASE = "https://api.groq.com/openai/v1"
# ClinePass subscription models through Cline's OpenAI-compatible API.
CLINE_DEFAULT_BASE = "https://api.cline.bot/api/v1"
CEREBRAS_DEFAULT_BASE = "https://api.cerebras.ai/v1"
SAMBANOVA_DEFAULT_BASE = "https://api.sambanova.ai/v1"
# Kilo.ai gateway OpenAI-compatible Chat Completions API.
KILO_DEFAULT_BASE = "https://api.kilo.ai/api/gateway"
OPENAI_CODEX_DEFAULT_BASE = "https://chatgpt.com/backend-api/codex"
# xAI OpenAI-compatible Chat Completions API.
XAI_DEFAULT_BASE = "https://api.x.ai/v1"
ALIBABA_CLOUD_DEFAULT_BASE = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
# QwenCloud Token Plan OpenAI-compatible Chat Completions API.
QWENCLOUD_DEFAULT_BASE = (
    "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
)
# QwenCloud Coding Plan OpenAI-compatible Chat Completions API.
QWENCLOUD_CODING_DEFAULT_BASE = "https://coding-intl.dashscope.aliyuncs.com/v1"
# Together AI OpenAI-compatible Chat Completions API.
TOGETHER_DEFAULT_BASE = "https://api.together.ai/v1"
# DeepInfra OpenAI-compatible Chat Completions API.
DEEPINFRA_DEFAULT_BASE = "https://api.deepinfra.com/v1/openai"
# SiliconFlow OpenAI-compatible Chat Completions API.
SILICONFLOW_DEFAULT_BASE = "https://api.siliconflow.com/v1"
# Nebius Token Factory OpenAI-compatible Chat Completions API.
NEBIUS_DEFAULT_BASE = "https://api.tokenfactory.nebius.com/v1"
# Scaleway Generative APIs OpenAI-compatible Chat Completions API.
SCALEWAY_DEFAULT_BASE = "https://api.scaleway.ai/v1"
# Chutes OpenAI-compatible Chat Completions API.
CHUTES_DEFAULT_BASE = "https://llm.chutes.ai/v1"
# Featherless AI OpenAI-compatible Chat Completions API.
FEATHERLESS_DEFAULT_BASE = "https://api.featherless.ai/v1"
# TokenRouter OpenAI-compatible Chat Completions gateway.
TOKENROUTER_DEFAULT_BASE = "https://api.tokenrouter.com/v1"
# NaraRoute OpenAI-compatible Chat Completions gateway.
NARAROUTE_DEFAULT_BASE = "https://router.bynara.id/v1"
# Poolside AI OpenAI-compatible Chat Completions API.
POOLSIDE_DEFAULT_BASE = "https://inference.poolside.ai/v1"
# LLM7.io OpenAI-compatible Chat Completions API.
LLM7_DEFAULT_BASE = "https://api.llm7.io/v1"
# Lightning AI Model APIs OpenAI-compatible Chat Completions gateway.
LIGHTNING_DEFAULT_BASE = "https://lightning.ai/api/v1"
# Experiential Labs OpenAI-compatible Chat Completions gateway.
EXPERIENTIAL_DEFAULT_BASE = "https://api.experientiallabs.ai/v1"
# Cheaper Inference OpenAI-compatible Chat Completions gateway.
CHEAPERINFERENCE_DEFAULT_BASE = "https://api.cheaperinference.com/v1"
# OrcaRouter OpenAI-compatible multi-provider gateway.
ORCAROUTER_DEFAULT_BASE = "https://api.orcarouter.ai/v1"
# Atlas Cloud OpenAI-compatible multi-provider gateway.
ATLASCLOUD_DEFAULT_BASE = "https://api.atlascloud.ai/v1"
# xKiro OpenAI-compatible multi-provider gateway.
XKIRO_DEFAULT_BASE = "https://api.xkiro.com/v1"
# Opper OpenAI-compatible Chat Completions gateway.
OPPER_DEFAULT_BASE = "https://api.opper.ai/v3/compat"
# Cheapestinference OpenAI-compatible flat-rate subscription gateway.
CHEAPESTINFERENCE_DEFAULT_BASE = "https://api.cheapestinference.com/v1"
# Agnes AI OpenAI-compatible Chat Completions API.
AGNES_DEFAULT_BASE = "https://apihub.agnes-ai.com/v1"
# ZenMux OpenAI-compatible Chat Completions gateway.
ZENMUX_DEFAULT_BASE = "https://zenmux.ai/api/v1"
# W&B Serverless Inference OpenAI-compatible API.
WANDB_INFERENCE_DEFAULT_BASE = "https://api.inference.wandb.ai/v1"


class ProviderAuthKind(StrEnum):
    """How a customer makes one provider available."""

    CONFIGURATION = "configuration"
    CONNECTED_ACCOUNT = "connected_account"


@dataclass(frozen=True, slots=True)
class ProviderOption:
    """One provider setting beyond its key, base URL and proxy."""

    name: str
    env: str
    label: str
    description: str
    required: bool = False
    default: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderDescriptor:
    """Metadata for building :class:`~providers.base.ProviderConfig` and factory wiring."""

    provider_id: str
    display_name: str
    website_url: str
    logo_filename: str
    auth_kind: ProviderAuthKind = ProviderAuthKind.CONFIGURATION
    credential_env: str | None = None
    credential_url: str | None = None
    static_credential: str | None = None
    default_base_url: str | None = None
    base_url_env: str | None = None
    proxy_env: str | None = None
    options: tuple[ProviderOption, ...] = ()
    native_messages_passthrough: bool = False
    # Local providers run on the user's machine.
    local: bool = False
    append_v1: bool = False

    def api_base(self, configured: str) -> str:
        """Resolve the API base used by clients, discovery and status checks."""
        base = configured.rstrip("/")
        if self.append_v1 and not base.endswith("/v1"):
            return f"{base}/v1"
        return base

    def configuration_envs(self) -> tuple[str, ...]:
        """Return env keys whose values must resolve for this provider to run."""
        envs = [
            *((self.credential_env,) if self.credential_env not in (None, "") else ()),
            *(
                (self.base_url_env,)
                if self.base_url_env not in (None, "") and self.default_base_url is None
                else ()
            ),
            *(option.env for option in self.options if option.required),
        ]
        if len(envs) == 0 and self.local and self.base_url_env not in (None, ""):
            envs.append(self.base_url_env)
        return tuple(envs)


PROVIDER_CATALOG: dict[str, ProviderDescriptor] = {
    "nvidia_nim": ProviderDescriptor(
        provider_id="nvidia_nim",
        display_name="NVIDIA NIM",
        website_url="https://build.nvidia.com/",
        logo_filename="nvidia-color.svg",
        credential_env="NVIDIA_NIM_API_KEY",
        credential_url="https://build.nvidia.com/settings/api-keys",
        default_base_url=NVIDIA_NIM_DEFAULT_BASE,
        proxy_env="NVIDIA_NIM_PROXY",
    ),
    "open_router": ProviderDescriptor(
        provider_id="open_router",
        display_name="OpenRouter",
        website_url="https://openrouter.ai/",
        logo_filename="openrouter.svg",
        credential_env="OPENROUTER_API_KEY",
        credential_url="https://openrouter.ai/keys",
        default_base_url=OPENROUTER_DEFAULT_BASE,
        proxy_env="OPENROUTER_PROXY",
    ),
    "groq": ProviderDescriptor(
        provider_id="groq",
        display_name="Groq",
        website_url="https://groq.com/",
        logo_filename="groq.svg",
        credential_env="GROQ_API_KEY",
        credential_url="https://console.groq.com/keys",
        default_base_url=GROQ_DEFAULT_BASE,
        proxy_env="GROQ_PROXY",
    ),
    "cline_pass": ProviderDescriptor(
        provider_id="cline_pass",
        display_name="ClinePass",
        website_url="https://cline.bot/",
        logo_filename="cline.svg",
        credential_env="CLINE_API_KEY",
        credential_url="https://app.cline.bot",
        default_base_url=CLINE_DEFAULT_BASE,
        proxy_env="CLINE_PASS_PROXY",
    ),
    "openai": ProviderDescriptor(
        provider_id="openai",
        display_name="OpenAI / ChatGPT",
        website_url="https://openai.com/",
        logo_filename="openai.svg",
        auth_kind=ProviderAuthKind.CONNECTED_ACCOUNT,
        default_base_url=OPENAI_CODEX_DEFAULT_BASE,
        proxy_env="OPENAI_PROXY",
    ),
    "openai_api": ProviderDescriptor(
        provider_id="openai_api",
        display_name="OpenAI API",
        website_url="https://platform.openai.com/",
        logo_filename="openai.svg",
        credential_env="OPENAI_API_KEY",
        credential_url="https://platform.openai.com/api-keys",
        default_base_url="https://api.openai.com/v1",
        proxy_env="OPENAI_API_PROXY",
    ),
    "anthropic": ProviderDescriptor(
        provider_id="anthropic",
        display_name="Anthropic",
        website_url="https://www.anthropic.com/",
        logo_filename="anthropic.svg",
        credential_env="ANTHROPIC_API_KEY",
        credential_url="https://platform.claude.com/settings/keys",
        default_base_url="https://api.anthropic.com/v1",
        proxy_env="ANTHROPIC_PROXY",
        options=(
            ProviderOption(
                name="workspace_id",
                env="ANTHROPIC_WORKSPACE_ID",
                label="Anthropic Workspace ID",
                description=(
                    "Optional for workspace-scoped keys. "
                    "Required for multi-workspace API keys."
                ),
            ),
        ),
        native_messages_passthrough=True,
    ),
    "github_copilot": ProviderDescriptor(
        provider_id="github_copilot",
        display_name="GitHub Copilot",
        website_url="https://github.com/features/copilot",
        logo_filename="githubcopilot.svg",
        auth_kind=ProviderAuthKind.CONNECTED_ACCOUNT,
        default_base_url="https://api.githubcopilot.com",
    ),
    "xai": ProviderDescriptor(
        provider_id="xai",
        display_name="xAI (Grok)",
        website_url="https://x.ai/",
        logo_filename="xai.svg",
        credential_env="XAI_API_KEY",
        credential_url="https://console.x.ai/team/default/api-keys",
        default_base_url=XAI_DEFAULT_BASE,
        proxy_env="XAI_PROXY",
    ),
    "alibaba_cloud": ProviderDescriptor(
        provider_id="alibaba_cloud",
        display_name="Alibaba Cloud",
        website_url="https://www.alibabacloud.com/en/product/modelstudio",
        logo_filename="alibabacloud-color.svg",
        credential_env="ALIBABA_CLOUD_API_KEY",
        credential_url="https://www.alibabacloud.com/help/en/model-studio/get-api-key",
        default_base_url=ALIBABA_CLOUD_DEFAULT_BASE,
        base_url_env="ALIBABA_CLOUD_BASE_URL",
        proxy_env="ALIBABA_CLOUD_PROXY",
    ),
    "qwencloud": ProviderDescriptor(
        provider_id="qwencloud",
        display_name="QwenCloud Token Plan",
        website_url="https://qwencloud.com/",
        logo_filename="qwen-color.svg",
        credential_env="QWENCLOUD_API_KEY",
        credential_url="https://home.qwencloud.com/api-keys",
        default_base_url=QWENCLOUD_DEFAULT_BASE,
        proxy_env="QWENCLOUD_PROXY",
    ),
    "qwencloud_coding": ProviderDescriptor(
        provider_id="qwencloud_coding",
        display_name="QwenCloud Coding Plan",
        website_url="https://qwencloud.com/",
        logo_filename="qwen-color.svg",
        credential_env="QWENCLOUD_CODING_API_KEY",
        credential_url="https://home.qwencloud.com/api-keys",
        default_base_url=QWENCLOUD_CODING_DEFAULT_BASE,
        proxy_env="QWENCLOUD_CODING_PROXY",
    ),
    "together": ProviderDescriptor(
        provider_id="together",
        display_name="Together AI",
        website_url="https://www.together.ai/",
        logo_filename="together-color.svg",
        credential_env="TOGETHER_API_KEY",
        credential_url="https://api.together.ai/settings/api-keys",
        default_base_url=TOGETHER_DEFAULT_BASE,
        proxy_env="TOGETHER_PROXY",
    ),
    "deepinfra": ProviderDescriptor(
        provider_id="deepinfra",
        display_name="DeepInfra",
        website_url="https://deepinfra.com/",
        logo_filename="deepinfra-color.svg",
        credential_env="DEEPINFRA_API_KEY",
        credential_url="https://deepinfra.com/dash/api_keys",
        default_base_url=DEEPINFRA_DEFAULT_BASE,
        proxy_env="DEEPINFRA_PROXY",
    ),
    "siliconflow": ProviderDescriptor(
        provider_id="siliconflow",
        display_name="SiliconFlow",
        website_url="https://siliconflow.com/",
        logo_filename="siliconcloud-color.svg",
        credential_env="SILICONFLOW_API_KEY",
        credential_url="https://cloud.siliconflow.com/account/ak",
        default_base_url=SILICONFLOW_DEFAULT_BASE,
        proxy_env="SILICONFLOW_PROXY",
    ),
    "nebius": ProviderDescriptor(
        provider_id="nebius",
        display_name="Nebius Token Factory",
        website_url="https://tokenfactory.nebius.com/",
        logo_filename="nebius.svg",
        credential_env="NEBIUS_API_KEY",
        credential_url="https://tokenfactory.nebius.com/project/api-keys",
        default_base_url=NEBIUS_DEFAULT_BASE,
        proxy_env="NEBIUS_PROXY",
    ),
    "chutes": ProviderDescriptor(
        provider_id="chutes",
        display_name="Chutes",
        website_url="https://chutes.ai/",
        logo_filename="chutes.png",
        credential_env="CHUTES_API_KEY",
        credential_url="https://chutes.ai/docs/getting-started/authentication",
        default_base_url=CHUTES_DEFAULT_BASE,
        proxy_env="CHUTES_PROXY",
    ),
    "featherless": ProviderDescriptor(
        provider_id="featherless",
        display_name="Featherless AI",
        website_url="https://featherless.ai/",
        logo_filename="featherless-color.svg",
        credential_env="FEATHERLESS_API_KEY",
        credential_url="https://featherless.ai/account/api-keys",
        default_base_url=FEATHERLESS_DEFAULT_BASE,
        proxy_env="FEATHERLESS_PROXY",
    ),
    "agnes": ProviderDescriptor(
        provider_id="agnes",
        display_name="Agnes AI",
        website_url="https://agnes-ai.com/",
        logo_filename="agnesai.svg",
        credential_env="AGNES_API_KEY",
        credential_url="https://agnes-ai.com/",
        default_base_url=AGNES_DEFAULT_BASE,
        proxy_env="AGNES_PROXY",
    ),
    "zenmux": ProviderDescriptor(
        provider_id="zenmux",
        display_name="ZenMux",
        website_url="https://zenmux.ai/",
        logo_filename="zenmux.svg",
        credential_env="ZENMUX_API_KEY",
        credential_url="https://zenmux.ai/platform/pay-as-you-go",
        default_base_url=ZENMUX_DEFAULT_BASE,
        proxy_env="ZENMUX_PROXY",
    ),
    "wandb": ProviderDescriptor(
        provider_id="wandb",
        display_name="W&B Inference",
        website_url="https://wandb.ai/site/inference/",
        logo_filename="wandb.png",
        credential_env="WANDB_API_KEY",
        credential_url="https://wandb.ai/settings",
        default_base_url=WANDB_INFERENCE_DEFAULT_BASE,
        proxy_env="WANDB_PROXY",
    ),
    "azure_openai": ProviderDescriptor(
        provider_id="azure_openai",
        display_name="Azure OpenAI",
        website_url="https://azure.microsoft.com/en-us/products/ai-services/openai-service/",
        logo_filename="azure-color.svg",
        credential_env="AZURE_OPENAI_API_KEY",
        credential_url="https://ai.azure.com/",
        base_url_env="AZURE_OPENAI_BASE_URL",
        proxy_env="AZURE_OPENAI_PROXY",
    ),
    "gemini": ProviderDescriptor(
        provider_id="gemini",
        display_name="Gemini",
        website_url="https://ai.google.dev/",
        logo_filename="gemini-color.svg",
        credential_env="GEMINI_API_KEY",
        credential_url="https://aistudio.google.com/apikey",
        default_base_url=GEMINI_DEFAULT_BASE,
        proxy_env="GEMINI_PROXY",
    ),
    "vertex": ProviderDescriptor(
        provider_id="vertex",
        display_name="Google Vertex AI",
        website_url="https://cloud.google.com/vertex-ai",
        logo_filename="vertexai-color.svg",
        credential_url=(
            "https://cloud.google.com/docs/authentication/"
            "set-up-adc-local-dev-environment"
        ),
        default_base_url=VERTEX_AI_API_ROOT,
        proxy_env="VERTEX_PROXY",
        options=(
            ProviderOption(
                name="project_id",
                env="VERTEX_PROJECT_ID",
                label="Google Cloud Project ID",
                description=(
                    "Google Cloud project used for Vertex AI. Authentication uses "
                    "Application Default Credentials (ADC)."
                ),
                required=True,
            ),
            ProviderOption(
                name="location",
                env="VERTEX_LOCATION",
                label="Vertex AI Location",
                description=(
                    "Use global for the global Vertex AI endpoint or a region such as "
                    "us-central1."
                ),
                default="global",
            ),
        ),
    ),
    "deepseek": ProviderDescriptor(
        provider_id="deepseek",
        display_name="DeepSeek",
        website_url="https://www.deepseek.com/",
        logo_filename="deepseek-color.svg",
        credential_env="DEEPSEEK_API_KEY",
        credential_url="https://platform.deepseek.com/api_keys",
        default_base_url=DEEPSEEK_DEFAULT_BASE,
    ),
    "mistral": ProviderDescriptor(
        provider_id="mistral",
        display_name="Mistral",
        website_url="https://mistral.ai/",
        logo_filename="mistral-color.svg",
        credential_env="MISTRAL_API_KEY",
        credential_url="https://console.mistral.ai/",
        default_base_url=MISTRAL_DEFAULT_BASE,
        proxy_env="MISTRAL_PROXY",
    ),
    "mistral_codestral": ProviderDescriptor(
        provider_id="mistral_codestral",
        display_name="Mistral Codestral",
        website_url="https://mistral.ai/",
        logo_filename="mistral-color.svg",
        credential_env="CODESTRAL_API_KEY",
        credential_url="https://console.mistral.ai/",
        default_base_url=CODESTRAL_DEFAULT_BASE,
        proxy_env="CODESTRAL_PROXY",
    ),
    "opencode_zen": ProviderDescriptor(
        provider_id="opencode_zen",
        display_name="OpenCode Zen",
        website_url="https://opencode.ai/zen",
        logo_filename="opencode.svg",
        credential_env="OPENCODE_API_KEY",
        credential_url="https://opencode.ai/auth",
        default_base_url=OPENCODE_ZEN_DEFAULT_BASE,
        proxy_env="OPENCODE_ZEN_PROXY",
    ),
    "opencode_go": ProviderDescriptor(
        provider_id="opencode_go",
        display_name="OpenCode Go",
        website_url="https://opencode.ai/go",
        logo_filename="opencode.svg",
        credential_env="OPENCODE_API_KEY",
        credential_url="https://opencode.ai/auth",
        default_base_url=OPENCODE_GO_DEFAULT_BASE,
        proxy_env="OPENCODE_GO_PROXY",
    ),
    "vercel": ProviderDescriptor(
        provider_id="vercel",
        display_name="Vercel AI Gateway",
        website_url="https://vercel.com/ai-gateway",
        logo_filename="vercel.svg",
        credential_env="AI_GATEWAY_API_KEY",
        credential_url="https://vercel.com/docs/ai-gateway",
        default_base_url=VERCEL_AI_GATEWAY_DEFAULT_BASE,
        proxy_env="VERCEL_AI_GATEWAY_PROXY",
    ),
    "bedrock": ProviderDescriptor(
        provider_id="bedrock",
        display_name="Amazon Bedrock",
        website_url="https://aws.amazon.com/bedrock/",
        logo_filename="bedrock-color.svg",
        credential_env="AWS_BEARER_TOKEN_BEDROCK",
        credential_url="https://console.aws.amazon.com/bedrock/",
        default_base_url=BEDROCK_DEFAULT_BASE,
        base_url_env="BEDROCK_BASE_URL",
        proxy_env="BEDROCK_PROXY",
        append_v1=True,
    ),
    "huggingface": ProviderDescriptor(
        provider_id="huggingface",
        display_name="Hugging Face",
        website_url="https://huggingface.co/",
        logo_filename="huggingface-color.svg",
        credential_env="HUGGINGFACE_API_KEY",
        credential_url="https://huggingface.co/settings/tokens",
        default_base_url=HUGGINGFACE_DEFAULT_BASE,
        proxy_env="HUGGINGFACE_PROXY",
    ),
    "cohere": ProviderDescriptor(
        provider_id="cohere",
        display_name="Cohere",
        website_url="https://cohere.com/",
        logo_filename="cohere-color.svg",
        credential_env="COHERE_API_KEY",
        credential_url="https://dashboard.cohere.com/api-keys",
        default_base_url=COHERE_DEFAULT_BASE,
        proxy_env="COHERE_PROXY",
    ),
    "wafer": ProviderDescriptor(
        provider_id="wafer",
        display_name="Wafer",
        website_url="https://www.wafer.ai/",
        logo_filename="wafer.png",
        credential_env="WAFER_API_KEY",
        credential_url="https://www.wafer.ai/pass",
        default_base_url=WAFER_DEFAULT_BASE,
        proxy_env="WAFER_PROXY",
    ),
    "kimi": ProviderDescriptor(
        provider_id="kimi",
        display_name="Kimi",
        website_url="https://www.kimi.com/",
        logo_filename="kimi-color.svg",
        credential_env="KIMI_API_KEY",
        credential_url="https://platform.moonshot.cn/console/api-keys",
        default_base_url=KIMI_DEFAULT_BASE,
        proxy_env="KIMI_PROXY",
    ),
    "kimi_code": ProviderDescriptor(
        provider_id="kimi_code",
        display_name="Kimi Code",
        website_url="https://www.kimi.com/code",
        logo_filename="kimi-color.svg",
        credential_env="KIMI_CODE_API_KEY",
        credential_url="https://www.kimi.com/code/console",
        default_base_url=KIMI_CODE_DEFAULT_BASE,
        proxy_env="KIMI_CODE_PROXY",
    ),
    "kilo": ProviderDescriptor(
        provider_id="kilo",
        display_name="Kilo.ai",
        website_url="https://kilo.ai/",
        logo_filename="kilocode.svg",
        credential_env="KILO_API_KEY",
        credential_url="https://app.kilo.ai",
        default_base_url=KILO_DEFAULT_BASE,
        proxy_env="KILO_PROXY",
    ),
    "minimax": ProviderDescriptor(
        provider_id="minimax",
        display_name="MiniMax",
        website_url="https://www.minimax.io/",
        logo_filename="minimax-color.svg",
        credential_env="MINIMAX_API_KEY",
        credential_url="https://platform.minimax.io/user-center/basic-information/interface-key",
        default_base_url=MINIMAX_DEFAULT_BASE,
        proxy_env="MINIMAX_PROXY",
    ),
    "cerebras": ProviderDescriptor(
        provider_id="cerebras",
        display_name="Cerebras",
        website_url="https://www.cerebras.ai/",
        logo_filename="cerebras-color.svg",
        credential_env="CEREBRAS_API_KEY",
        credential_url="https://cloud.cerebras.ai",
        default_base_url=CEREBRAS_DEFAULT_BASE,
        proxy_env="CEREBRAS_PROXY",
    ),
    "sambanova": ProviderDescriptor(
        provider_id="sambanova",
        display_name="SambaNova",
        website_url="https://sambanova.ai/",
        logo_filename="sambanova-color.svg",
        credential_env="SAMBANOVA_API_KEY",
        credential_url="https://cloud.sambanova.ai/apis",
        default_base_url=SAMBANOVA_DEFAULT_BASE,
        proxy_env="SAMBANOVA_PROXY",
    ),
    "fireworks": ProviderDescriptor(
        provider_id="fireworks",
        display_name="Fireworks",
        website_url="https://fireworks.ai/",
        logo_filename="fireworks-color.svg",
        credential_env="FIREWORKS_API_KEY",
        credential_url="https://fireworks.ai/account/api-keys",
        default_base_url=FIREWORKS_DEFAULT_BASE,
        proxy_env="FIREWORKS_PROXY",
    ),
    "novita": ProviderDescriptor(
        provider_id="novita",
        display_name="Novita AI",
        website_url="https://novita.ai/",
        logo_filename="novita-color.svg",
        credential_env="NOVITA_API_KEY",
        credential_url="https://novita.ai/settings/key-management",
        default_base_url=NOVITA_DEFAULT_BASE,
        proxy_env="NOVITA_PROXY",
    ),
    "cloudflare": ProviderDescriptor(
        provider_id="cloudflare",
        display_name="Cloudflare",
        website_url="https://www.cloudflare.com/developer-platform/products/workers-ai/",
        logo_filename="cloudflare-color.svg",
        credential_env="CLOUDFLARE_API_TOKEN",
        credential_url="https://dash.cloudflare.com/profile/api-tokens",
        default_base_url=CLOUDFLARE_AI_REST_ROOT,
        proxy_env="CLOUDFLARE_PROXY",
        options=(
            ProviderOption(
                name="account_id",
                env="CLOUDFLARE_ACCOUNT_ID",
                label="Cloudflare Account ID",
                description=(
                    "Cloudflare account ID used to build the /accounts/{id}/ai/v1 "
                    "endpoint."
                ),
                required=True,
            ),
        ),
    ),
    "zai": ProviderDescriptor(
        provider_id="zai",
        display_name="Z.ai Coding Plan",
        website_url="https://z.ai/",
        logo_filename="zai.svg",
        credential_env="ZAI_API_KEY",
        credential_url="https://z.ai/manage-apikey/apikey-list",
        default_base_url=ZAI_CODING_DEFAULT_BASE,
        proxy_env="ZAI_PROXY",
    ),
    "zai_api": ProviderDescriptor(
        provider_id="zai_api",
        display_name="Z.ai API",
        website_url="https://z.ai/",
        logo_filename="zai.svg",
        credential_env="ZAI_API_KEY",
        credential_url="https://z.ai/manage-apikey/apikey-list",
        default_base_url=ZAI_API_DEFAULT_BASE,
        proxy_env="ZAI_API_PROXY",
    ),
    "tokenrouter": ProviderDescriptor(
        provider_id="tokenrouter",
        display_name="TokenRouter",
        website_url="https://www.tokenrouter.com/",
        logo_filename="tokenrouter.png",
        credential_env="TOKENROUTER_API_KEY",
        credential_url="https://www.tokenrouter.com/",
        default_base_url=TOKENROUTER_DEFAULT_BASE,
        proxy_env="TOKENROUTER_PROXY",
    ),
    "nararoute": ProviderDescriptor(
        provider_id="nararoute",
        display_name="NaraRoute",
        website_url="https://router.bynara.id/",
        logo_filename="nararoute.png",
        credential_env="NARAROUTE_API_KEY",
        credential_url="https://router.bynara.id/keys",
        default_base_url=NARAROUTE_DEFAULT_BASE,
        proxy_env="NARAROUTE_PROXY",
    ),
    "poolside": ProviderDescriptor(
        provider_id="poolside",
        display_name="Poolside AI",
        website_url="https://poolside.ai/",
        logo_filename="poolside-color.svg",
        credential_env="POOLSIDE_API_KEY",
        credential_url="https://platform.poolside.ai/",
        default_base_url=POOLSIDE_DEFAULT_BASE,
        proxy_env="POOLSIDE_PROXY",
    ),
    "llm7": ProviderDescriptor(
        provider_id="llm7",
        display_name="LLM7.io",
        website_url="https://llm7.io/",
        logo_filename="llm7.png",
        credential_env="LLM7_API_KEY",
        credential_url="https://dash.llm7.io/",
        default_base_url=LLM7_DEFAULT_BASE,
        proxy_env="LLM7_PROXY",
    ),
    "scaleway": ProviderDescriptor(
        provider_id="scaleway",
        display_name="Scaleway",
        website_url="https://www.scaleway.com/",
        logo_filename="scaleway.svg",
        credential_env="SCW_SECRET_KEY",
        credential_url="https://console.scaleway.com/iam/api-keys",
        default_base_url=SCALEWAY_DEFAULT_BASE,
        proxy_env="SCW_PROXY",
    ),
    "lightning": ProviderDescriptor(
        provider_id="lightning",
        display_name="Lightning AI",
        website_url="https://lightning.ai/",
        logo_filename="lightning.png",
        credential_env="LIGHTNING_API_KEY",
        credential_url="https://lightning.ai/lightning-ai/model-apis/models",
        default_base_url=LIGHTNING_DEFAULT_BASE,
        proxy_env="LIGHTNING_PROXY",
    ),
    "experiential": ProviderDescriptor(
        provider_id="experiential",
        display_name="Experiential Labs",
        website_url="https://www.experientiallabs.ai/",
        logo_filename="experiential.svg",
        credential_env="EXPLABS_API_KEY",
        credential_url="https://platform.experientiallabs.ai/settings/api-keys",
        default_base_url=EXPERIENTIAL_DEFAULT_BASE,
        proxy_env="EXPLABS_PROXY",
    ),
    "cheaperinference": ProviderDescriptor(
        provider_id="cheaperinference",
        display_name="Cheaper Inference",
        website_url="https://cheaperinference.com/",
        logo_filename="cheaperinference.svg",
        credential_env="CHEAPER_INFERENCE_API_KEY",
        credential_url="https://cheaperinference.com/signup",
        default_base_url=CHEAPERINFERENCE_DEFAULT_BASE,
        proxy_env="CHEAPER_INFERENCE_PROXY",
    ),
    "orcarouter": ProviderDescriptor(
        provider_id="orcarouter",
        display_name="OrcaRouter",
        website_url="https://www.orcarouter.ai/",
        logo_filename="orcarouter.png",
        credential_env="ORCAROUTER_API_KEY",
        credential_url="https://www.orcarouter.ai/console",
        default_base_url=ORCAROUTER_DEFAULT_BASE,
        proxy_env="ORCAROUTER_PROXY",
    ),
    "atlascloud": ProviderDescriptor(
        provider_id="atlascloud",
        display_name="Atlas Cloud",
        website_url="https://www.atlascloud.ai/",
        logo_filename="atlascloud.svg",
        credential_env="ATLASCLOUD_API_KEY",
        credential_url="https://console.atlascloud.ai/api-keys",
        default_base_url=ATLASCLOUD_DEFAULT_BASE,
        proxy_env="ATLASCLOUD_PROXY",
    ),
    "xkiro": ProviderDescriptor(
        provider_id="xkiro",
        display_name="xKiro",
        website_url="https://xkiro.com/",
        logo_filename="xkiro.png",
        credential_env="XKIRO_API_KEY",
        credential_url="https://xkiro.com/dashboard/api/keys",
        default_base_url=XKIRO_DEFAULT_BASE,
        proxy_env="XKIRO_PROXY",
    ),
    "opper": ProviderDescriptor(
        provider_id="opper",
        display_name="Opper",
        website_url="https://opper.ai/",
        logo_filename="opper.svg",
        credential_env="OPPER_API_KEY",
        credential_url="https://platform.opper.ai/",
        default_base_url=OPPER_DEFAULT_BASE,
        proxy_env="OPPER_PROXY",
    ),
    "cheapestinference": ProviderDescriptor(
        provider_id="cheapestinference",
        display_name="Cheapestinference",
        website_url="https://cheapestinference.com/",
        logo_filename="cheapestinference.svg",
        credential_env="CHEAPESTINFERENCE_API_KEY",
        credential_url="https://cheapestinference.com/",
        default_base_url=CHEAPESTINFERENCE_DEFAULT_BASE,
        proxy_env="CHEAPESTINFERENCE_PROXY",
    ),
    "ollama_cloud": ProviderDescriptor(
        provider_id="ollama_cloud",
        display_name="Ollama Cloud",
        website_url="https://ollama.com/",
        logo_filename="ollama.svg",
        credential_env="OLLAMA_API_KEY",
        credential_url="https://ollama.com/settings/keys",
        default_base_url=OLLAMA_CLOUD_DEFAULT_BASE,
        proxy_env="OLLAMA_CLOUD_PROXY",
    ),
    "lmstudio": ProviderDescriptor(
        provider_id="lmstudio",
        display_name="LM Studio",
        website_url="https://lmstudio.ai/",
        logo_filename="lmstudio.svg",
        static_credential="lm-studio",
        default_base_url=LMSTUDIO_DEFAULT_BASE,
        base_url_env="LM_STUDIO_BASE_URL",
        proxy_env="LMSTUDIO_PROXY",
        local=True,
    ),
    "llamacpp": ProviderDescriptor(
        provider_id="llamacpp",
        display_name="LLaMA.cpp",
        website_url="https://github.com/ggml-org/llama.cpp",
        logo_filename="llamacpp.svg",
        static_credential="llamacpp",
        default_base_url=LLAMACPP_DEFAULT_BASE,
        base_url_env="LLAMACPP_BASE_URL",
        proxy_env="LLAMACPP_PROXY",
        local=True,
        append_v1=True,
    ),
    "ollama": ProviderDescriptor(
        provider_id="ollama",
        display_name="Ollama",
        website_url="https://ollama.com/",
        logo_filename="ollama.svg",
        static_credential="ollama",
        default_base_url=OLLAMA_DEFAULT_BASE,
        base_url_env="OLLAMA_BASE_URL",
        local=True,
        append_v1=True,
    ),
}

# Key order:
# NVIDIA NIM, OpenRouter, and Groq lead the customer-facing ranking;
# OpenCode gateways remain adjacent,
# Vercel / Hugging Face / Cohere follow gateway-style remotes,
# then cloud gateways, Ollama Cloud, and local providers per project plan
# (github.com/cheahjs/free-llm-api-resources Free Providers TOC as rough guide
# beyond fixed slots).
# ``SUPPORTED_PROVIDER_IDS`` inherits this insertion order for UI and error-message listing.
SUPPORTED_PROVIDER_IDS: tuple[str, ...] = tuple(PROVIDER_CATALOG.keys())

if len(set(SUPPORTED_PROVIDER_IDS)) != len(SUPPORTED_PROVIDER_IDS):
    raise AssertionError("Duplicate provider ids in PROVIDER_CATALOG key order")
