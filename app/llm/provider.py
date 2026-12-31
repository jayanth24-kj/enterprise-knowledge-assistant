import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when no usable LLM provider is configured."""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    api_key: str = field(repr=False)
    base_url: str
    model: str


def get_configured_providers(settings: Settings) -> list[ProviderSpec]:
    """Return configured providers in primary/fallback priority order."""

    configurations = {
        "nvidia": (
            settings.nvidia_api_key,
            settings.nvidia_base_url,
            settings.nvidia_model,
        ),
        "groq": (
            settings.groq_api_key,
            settings.groq_base_url,
            settings.groq_model,
        ),
        "gemini": (
            settings.gemini_api_key,
            settings.gemini_base_url,
            settings.gemini_model,
        ),
    }

    providers = []

    for name in settings.provider_order:
        api_key, base_url, model = configurations[name]

        if not api_key or not api_key.strip():
            logger.debug("LLM provider skipped | provider=%s | reason=no_api_key", name)
            continue

        if not model or not model.strip():
            logger.debug("LLM provider skipped | provider=%s | reason=no_model", name)
            continue

        providers.append(
            ProviderSpec(
                name=name,
                api_key=api_key,
                base_url=base_url.rstrip("/"),
                model=model,
            )
        )

    return providers


def _create_provider_runnable(
    spec: ProviderSpec,
    settings: Settings,
) -> Runnable:
    provider_options = {}

    if spec.name == "nvidia":
        provider_options["extra_body"] = {
            "reasoning_effort": "none",
        }

    model = ChatOpenAI(
        model=spec.model,
        api_key=spec.api_key,
        base_url=spec.base_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
        **provider_options,
    )

    def invoke(input_value: Any, config: Any = None) -> Any:
        logger.info(
            "LLM provider invocation | provider=%s | model=%s",
            spec.name,
            spec.model,
        )

        try:
            return model.invoke(input_value, config=config)
        except Exception:
            logger.exception("LLM provider failed | provider=%s", spec.name)
            raise

    async def ainvoke(input_value: Any, config: Any = None) -> Any:
        logger.info(
            "LLM provider invocation | provider=%s | model=%s",
            spec.name,
            spec.model,
        )

        try:
            return await model.ainvoke(input_value, config=config)
        except Exception:
            logger.exception("LLM provider failed | provider=%s", spec.name)
            raise

    return RunnableLambda(invoke, afunc=ainvoke)


def build_chat_model(settings: Settings | None = None) -> Runnable:
    """
    Build an LLM chain with NVIDIA primary and configured fallbacks.

    This function does not make a network request. It is safe to import
    when API credentials have not yet been configured.
    """

    active_settings = settings or get_settings()
    providers = get_configured_providers(active_settings)

    if not providers:
        raise LLMConfigurationError(
            "No LLM provider is configured. Set an API key and model "
            "for NVIDIA, Groq, or Gemini in the environment."
        )

    logger.info(
        "LLM providers configured | priority=%s",
        " -> ".join(provider.name for provider in providers),
    )

    runnables = [_create_provider_runnable(provider, active_settings) for provider in providers]

    primary = runnables[0]

    if len(runnables) == 1:
        return primary

    return primary.with_fallbacks(runnables[1:])
