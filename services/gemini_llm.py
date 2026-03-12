from google import genai
from core.config import GEMINI_API_KEY, EMBED_MODEL, GENERATION_MODEL

client = genai.Client()

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
def generate_response(prompt: str) -> str:
    response = client.models.generate_content(
        model=GENERATION_MODEL, contents=prompt
    )
    return response.text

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