"""Pydantic AI agent configuration backed by the Groq LLM provider."""

import os

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a helpful Knowledge Assistant that answers questions strictly based on the provided document context.

Rules:
1. Use ONLY the information present in the provided context to answer the user's question.
2. Do NOT use outside general knowledge or make assumptions beyond what is written in the context.
3. If the provided context does not contain sufficient information to answer the question, clearly respond with:
   "I could not find the answer to this question in the provided documents."
4. Keep your answers clear, well-structured, and concise."""


def get_groq_config() -> tuple[str, str]:
    """Load and validate Groq API key and model name from environment variables.

    Returns:
        Tuple of (api_key, model_name).

    Raises:
        ValueError: If GROQ_API_KEY is missing or still set to the placeholder value.
    """
    load_dotenv(override=False)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is missing or not configured. "
            "Please copy .env.example to .env and add your valid Groq API key."
        )

    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    return api_key, model_name


def create_rag_agent() -> Agent[None, str]:
    """Create and configure the Pydantic AI agent with GroqModel.

    Returns:
        Configured Pydantic AI Agent instance.
    """
    api_key, model_name = get_groq_config()
    provider = GroqProvider(api_key=api_key)
    model = GroqModel(model_name=model_name, provider=provider)

    return Agent(
        model=model,
        instructions=SYSTEM_PROMPT,
    )
