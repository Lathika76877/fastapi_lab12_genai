import os
import time
from typing import Any, Dict, Type
from fastapi import HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from sqlalchemy.orm import Session
from . import models, schemas

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")

SCHEMA_REGISTRY: Dict[str, Type[BaseModel]] = {
    "support_ticket": schemas.SupportTicketExtraction,
    "candidate_profile": schemas.CandidateProfileExtraction,
}

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an enterprise data extraction engine. Extract structured attributes accurately "
            "from the provided text strictly adhering to the target schema. Do not invent facts not present in the input.",
        ),
        ("human", "{raw_text}"),
    ]
)


def _build_chat_model(temperature: float = 0.0, max_tokens: int = 512) -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "sk-your-openai-api-key-here":
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured. Set a valid key in .env and restart the API container.",
        )
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
        base_url=base_url,
    )


def extract_structured_data(
    db: Session,
    user_id: int,
    raw_text: str,
    extraction_type: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    target_schema = SCHEMA_REGISTRY.get(extraction_type)
    if target_schema is None:
        raise HTTPException(status_code=400, detail=f"Unsupported extraction_type: {extraction_type}")

    start_time = time.perf_counter()
    llm = _build_chat_model(temperature=temperature, max_tokens=max_tokens)
    structured_llm = llm.with_structured_output(target_schema, include_raw=True)
    chain = EXTRACTION_PROMPT | structured_llm

    try:
        result = chain.invoke({"raw_text": raw_text})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM structured extraction failed: {exc}")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    if result.get("parsing_error") is not None or result.get("parsed") is None:
        raise HTTPException(
            status_code=422,
            detail=f"Model output failed schema validation: {result.get('parsing_error')}",
        )

    parsed_obj: BaseModel = result["parsed"]
    raw_msg = result.get("raw")
    usage = getattr(raw_msg, "usage_metadata", None) or {}

    prompt_tokens = int(usage.get("input_tokens", 0))
    completion_tokens = int(usage.get("output_tokens", 0))
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

    # Persist token telemetry in PostgreSQL
    token_log = models.GenAITokenLog(
        user_id=user_id,
        endpoint="/genai/extract",
        model_name=LLM_MODEL_NAME,
        extraction_type=extraction_type,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=elapsed_ms,
    )
    db.add(token_log)
    db.commit()

    return {
        "extraction_type": extraction_type,
        "extracted_data": parsed_obj.model_dump(),
        "telemetry": {
            "model_used": LLM_MODEL_NAME,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": elapsed_ms,
        },
    }