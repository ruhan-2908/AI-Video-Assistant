"""One place that creates the chat model used by every step."""
import os
import time

import httpx
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableLambda

# Shared by all calls so the pipeline does not fire requests in a burst.
_rate_limiter = InMemoryRateLimiter(requests_per_second=0.5)


def get_llm(temperature: float = 0.2):
    provider = os.getenv("LLM_PROVIDER", "mistral").strip().lower()

    if provider == "ollama":  # free, runs on your own computer
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            temperature=temperature,
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")),
        )

    if provider != "mistral":
        raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}'. Use 'mistral' or 'ollama'.")

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY is not set. Add it to the .env file.")

    from langchain_mistralai import ChatMistralAI

    llm = ChatMistralAI(
        model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
        mistral_api_key=api_key,
        temperature=temperature,
        rate_limiter=_rate_limiter,
    )

    def call(prompt_value):
        for attempt in range(5):
            try:
                return llm.invoke(prompt_value)
            except httpx.HTTPStatusError as error:
                code = error.response.status_code
                if code == 401:
                    raise RuntimeError("Mistral rejected the API key (401). Check MISTRAL_API_KEY.") from error
                if code == 402:
                    raise RuntimeError(
                        "Mistral needs billing for API calls (402). Add credits in the Mistral "
                        "admin panel, or set LLM_PROVIDER=ollama in .env."
                    ) from error
                if (code != 429 and code < 500) or attempt == 4:
                    raise
                time.sleep(5 * 2 ** attempt)  # 5, 10, 20, 40 seconds

    return RunnableLambda(call)
