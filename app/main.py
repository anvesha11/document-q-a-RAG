from services.retrieval import retrieve_context
from services.gemini_llm import generate_response
from core.logger import setup_logger
from pydantic import BaseModel, Field
from services.semantic_cache import check_cache, update_cache

from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

import uuid
import logging
import time

limiter = Limiter(key_func=get_remote_address)
app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Define request structure
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="The question to answer")
    top_k: int = Field(3, ge=1, le=10, description="Number of context chunks to retrieve")

# 🔹 Initialize logger once
setup_logger()

# 🔹 Create logger instance for this file
logger = logging.getLogger(__name__)

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id

    return response

@app.get("/health")
def health_check():
    return {"status": "ok", "timestamp": time.time()}

@app.post("/ask")
@limiter.limit("10/minute")
def ask_question(body: QuestionRequest, http_request: Request, background_tasks: BackgroundTasks):
    question = body.question
    top_k = body.top_k

    logger.info(
            "request_started",
            extra={"request_id": http_request.state.request_id,
                "extra_data": {"question": question}}
        )
    total_start = time.time()

    cached = check_cache(question, request_id=http_request.state.request_id)
    if cached:
        total_latency = time.time() - total_start
        logger.info(
            "request_served_from_cache",
            extra={"request_id": http_request.state.request_id,
                "extra_data": {"total_latency_ms": round(total_latency * 1000, 2)}}
        )
        return {"answer": cached, "source": "cache", "total_latency_ms": round(total_latency * 1000, 2)}
    
    try:
        retrieval_start = time.time()
        context_str= retrieve_context(question, top_k=top_k, request_id=http_request.state.request_id)
        retrieval_latency = time.time() - retrieval_start
        logger.info(
                "retrieval_complete",
                extra={
                    "request_id": http_request.state.request_id,
                    "extra_data": {"latency_ms": round(retrieval_latency * 1000, 2)}}
            )
        prompt = f"""
    You are a helpful assistant. Answer the user's question based ONLY on the provided context. If the answer is not in the context, say "I don't know based on the provided documents."

    Context:
    {context_str}

    Question: {question}

    Answer:
    """
        # 🔹 LLM call
        llm_start = time.time()
        logger.info("prompt_size", 
                    extra={"request_id": http_request.state.request_id,
                        "extra_data": {"chars": len(prompt)}})
        answer = generate_response(prompt)
        llm_latency = time.time() - llm_start
        logger.info(
                "llm_complete",
                extra={"request_id": http_request.state.request_id,
                    "extra_data": {"latency_ms": round(llm_latency * 1000, 2)}}
            )
        # Fire-and-forget: cache write happens after response is sent
        background_tasks.add_task(update_cache, question, answer, http_request.state.request_id)
        total_latency = time.time() - total_start
        logger.info(
            "request_served_from_llm",
            extra={"request_id": http_request.state.request_id,
                "extra_data": {"total_latency_ms": round(total_latency * 1000, 2)}}
        )
        return {"answer": answer, "source": "llm", "total_latency_ms": round(total_latency * 1000, 2)}
    except Exception as e:
            logger.exception("request_failed", extra={"request_id": http_request.state.request_id})
            return JSONResponse(
                status_code=500,
                content={"error": "internal_error", "request_id": http_request.state.request_id}
            )
