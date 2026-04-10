from pinecone import Pinecone
from services.gemini_llm import embed_text
from core.config import PINECONE_API_KEY
import logging, uuid, time

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.80
CACHE_NAMESPACE = "semantic_cache"
CACHE_TTL_DAYS = 7  # cached answers older than this are treated as a miss

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("company-vectors")

def check_cache(question: str, request_id: str | None = None) -> str | None:
    """Embeds the question, queries the cache namespace,
    returns cached answer if similarity >= threshold AND not expired, else None."""
    query_vector = embed_text(question)[0]
    query_response = index.query(
        vector=query_vector,
        top_k=1,
        include_values=False,
        include_metadata=True,
        namespace=CACHE_NAMESPACE
    )

    matches = query_response.matches

    if matches:
        best_score = matches[0].score
        if best_score >= SIMILARITY_THRESHOLD:
            metadata = matches[0].metadata or {}

            # TTL check — reject stale entries
            cached_at = metadata.get("cached_at")
            if cached_at:
                age_days = (time.time() - float(cached_at)) / 86400
                if age_days > CACHE_TTL_DAYS:
                    logger.info(
                        "cache_expired",
                        extra={"request_id": request_id, "extra_data": {
                            "age_days": round(age_days, 1),
                            "ttl_days": CACHE_TTL_DAYS
                        }}
                    )
                    return None

            logger.info(
                "cache_hit",
                extra={"request_id": request_id, "extra_data": {
                    "score": round(best_score, 4),
                    "matched_question": metadata.get("question")
                }}
            )
            return metadata.get("answer")
        else:
            logger.info(
                "cache_miss",
                extra={"request_id": request_id, "extra_data": {
                    "best_score": round(best_score, 4),
                    "threshold": SIMILARITY_THRESHOLD
                }}
            )
    else:
        logger.info(
            "cache_miss",
            extra={"request_id": request_id, "extra_data": {"reason": "cache_empty"}}
        )

    return None

def update_cache(question: str, answer: str, request_id: str | None = None):
    """Embeds the question and stores it with the answer in the cache namespace."""
    question_vector = embed_text(question)[0]
    index.upsert(
        vectors=[{
            "id": str(uuid.uuid4()),
            "values": question_vector,
            "metadata": {
                "question": question,
                "answer": answer,
                "cached_at": time.time()   # Unix timestamp for TTL checks
            }
        }],
        namespace=CACHE_NAMESPACE
    )
    logger.info(
        "cache_updated",
        extra={"request_id": request_id, "extra_data": {"question": question}}
    )