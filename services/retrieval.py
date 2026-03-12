from pinecone import Pinecone
import time
import logging
from core.config import PINECONE_API_KEY
from services.gemini_llm import embed_text

logger = logging.getLogger(__name__)
# 🔹 Initialize Pinecone ONCE (not per request)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("company-vectors")

def retrieve_context(question, top_k=3, request_id=None):
    """
    Embeds the question and queries Pinecone to retrieve the most relevant text chunks.
    """
    
    # Convert question to vector (timed)
    embed_start = time.time()

    query_vector = embed_text(question)[0]

    embed_latency = time.time() - embed_start
    logger.info(
        "embedding_complete",
        extra={"request_id": request_id,
            "extra_data": {"latency_ms": round(embed_latency * 1000, 2)}}
    )
    
    # Query Pinecone for top k matches (timed)
    pinecone_start = time.time()
    search_results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_values=False,
        include_metadata=True
    )
    pinecone_latency = time.time() - pinecone_start
    logger.info(
        "pinecone_query_complete",
        extra={"request_id": request_id,
            "extra_data": {"latency_ms": round(pinecone_latency * 1000, 2), "top_k": top_k}}
    )
    
    # Retrieve the actual text from metadata
    contexts = []
    for match in search_results.matches:
        # Extract text from metadata (which we saved during ingestion)
        metadata = getattr(match, "metadata", None)
        if metadata and "text" in metadata:
            contexts.append(metadata["text"])
    
    # Combine the contexts into one string
    context_str = "\n\n---\n\n".join(contexts)
    
    return context_str
