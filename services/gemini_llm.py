import logging
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from core.config import GEMINI_API_KEY, EMBED_MODEL, GENERATION_MODEL

logger = logging.getLogger(__name__)

client = genai.Client()

_RETRY_POLICY = dict(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)


@retry(**_RETRY_POLICY)
def generate_response(prompt: str) -> str:
    response = client.models.generate_content(
        model=GENERATION_MODEL, contents=prompt
    )
    return response.text


@retry(**_RETRY_POLICY)
def embed_text(text: str) -> list[float]:
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text
    )
    embeddings = [e.values for e in result.embeddings]  # list of vectors
    return embeddings


def embed_texts_batch(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Embed multiple texts in batches — much faster than one call per text."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch
        )
        all_embeddings.extend([e.values for e in result.embeddings])
    return all_embeddings