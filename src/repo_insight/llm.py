"""
Shared chat-model factory for every query_*.py/router.py/app/pipelines.py
call site. config.LLM_PROVIDER picks the backend:

- "anthropic" (default): Claude via
  langchain-anthropic's ChatAnthropic (config.ANTHROPIC_MODEL, auth via
  ANTHROPIC_API_KEY). Claude Opus 5.5 rejects sampling params (temperature
  returns a 400) and thinking can't be disabled — depth is controlled with
  config.LLM_EFFORT instead, so build_llm()'s temperature arg is ignored here.
- "openai": ChatOpenAI against the real OpenAI API (config.LLM_MODEL).
"""
from langchain_core.language_models import BaseChatModel

import config


def build_llm(temperature: float = 0) -> BaseChatModel:
    if config.LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=config.ANTHROPIC_MODEL,
            api_key=config.ANTHROPIC_API_KEY,
            max_tokens=16000,
            effort=config.LLM_EFFORT,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.LLM_MODEL, temperature=temperature, api_key=config.OPENAI_API_KEY)


def with_structured_output(llm: BaseChatModel, schema):
    """
    llm.with_structured_output(schema), with a provider-appropriate method.
    ChatAnthropic's default ("function_calling") forces tool_choice to the
    schema tool, which Claude Opus 5.5 rejects with a 400 — "json_schema" uses
    the API's native structured outputs (output_config.format) instead.
    """
    if config.LLM_PROVIDER == "anthropic":
        return llm.with_structured_output(schema, method="json_schema")
    return llm.with_structured_output(schema)
