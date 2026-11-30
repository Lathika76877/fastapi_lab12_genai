from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error explanation")

    model_config = ConfigDict(
        json_schema_extra={"example": {"detail": "User not found"}}
    )


class UserBase(BaseModel):
    email: EmailStr = Field(
        ...,
        description="Unique corporate or team email address used for authentication",
        examples=["ananya.sharma@agilisium.com"],
    )
    full_name: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Full display name of the team member",
        examples=["Ananya Sharma"],
    )
    role: str = Field(
        default="member",
        description="Assigned functional role (e.g., member, developer, ai_engineer, admin)",
        examples=["ai_engineer"],
    )
    is_active: bool = Field(
        default=True,
        description="Indicates whether the user account is active and permitted to authenticate",
    )


class UserCreate(UserBase):
    password: str = Field(
        ...,
        min_length=8,
        description="Plaintext password (minimum 8 characters); hashed via bcrypt before storage",
        examples=["SecureAI#2026"],
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "email": "ananya.sharma@agilisium.com",
                "full_name": "Ananya Sharma",
                "role": "ai_engineer",
                "is_active": True,
                "password": "SecureAI#2026",
            }
        }
    )


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = Field(None, examples=["ananya.updated@agilisium.com"])
    full_name: Optional[str] = Field(
        None, min_length=2, max_length=100, examples=["Ananya S."]
    )
    role: Optional[str] = Field(None, examples=["lead_ai_engineer"])
    is_active: Optional[bool] = Field(None, examples=[True])

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "role": "lead_ai_engineer",
                "is_active": True,
            }
        }
    )


class UserResponse(UserBase):
    id: int = Field(..., description="Auto-incremented primary key identifier", examples=[1])
    created_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when the user record was created",
        examples=["2026-11-23T12:00:00Z"],
    )

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 1,
                "email": "ananya.sharma@agilisium.com",
                "full_name": "Ananya Sharma",
                "role": "ai_engineer",
                "is_active": True,
                "created_at": "2026-11-23T12:00:00Z",
            }
        },
    )


class Token(BaseModel):
    access_token: str = Field(..., description="Signed JWT Bearer access token")
    token_type: str = Field(default="bearer", description="OAuth2 token scheme type")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                "token_type": "bearer",
            }
        }
    )


class TokenData(BaseModel):
    email: Optional[str] = None


class RequestLogResponse(BaseModel):
    id: int = Field(..., description="Unique audit log entry ID", examples=[1])
    user_id: int = Field(
        ..., description="ID of the authenticated user who made the request", examples=[1]
    )
    path: str = Field(..., description="Requested URL path", examples=["/users/me"])
    method: str = Field(
        ..., description="HTTP method (GET, POST, PATCH, DELETE)", examples=["GET"]
    )
    status_code: int = Field(
        ..., description="HTTP response status code returned", examples=[200]
    )
    timestamp: datetime = Field(
        ...,
        description="UTC timestamp when the request completed",
        examples=["2026-11-24T10:30:00Z"],
    )

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 1,
                "user_id": 1,
                "path": "/users/me",
                "method": "GET",
                "status_code": 200,
                "timestamp": "2026-11-24T10:30:00Z",
            }
        },
    )


class ChunkPreview(BaseModel):
    chunk_index: int = Field(..., examples=[0])
    content: str = Field(
        ...,
        examples=[
            "FastAPI is a modern, high-performance web framework for building APIs..."
        ],
    )
    metadata_json: Dict[str, Any] = Field(
        ..., examples=[{"source": "ai_handbook.md", "chunk_index": 0}]
    )


class IngestResponse(BaseModel):
    source_filename: str = Field(..., examples=["ai_handbook.md"])
    chunks_indexed: int = Field(
        ...,
        description="Total number of vector chunks persisted in pgvector",
        examples=[12],
    )
    embedding_dimension: int = Field(default=384, examples=[384])
    sample_chunks: List[ChunkPreview]


class VectorSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Natural language search query",
        examples=["How does OAuth2 token expiration work?"],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of top matching chunks to retrieve",
        examples=[3],
    )
    source_filename: Optional[str] = Field(
        None,
        description="Optional metadata filter by exact document filename",
        examples=["ai_handbook.md"],
    )


class RetrievedChunk(BaseModel):
    id: int
    source_filename: str
    chunk_index: int
    content: str
    metadata_json: Dict[str, Any]
    similarity_score: float = Field(
        ...,
        description="Cosine similarity score (0.0 to 1.0, higher is more relevant)",
        examples=[0.8642],
    )


class VectorSearchResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        description="Natural language question to answer using ingested documents",
        examples=["What is our engineering policy on API authentication and token expiration?"],
    )
    top_k: int = Field(default=3, ge=1, le=10, examples=[3])
    min_similarity: float = Field(default=0.30, ge=0.0, le=1.0, examples=[0.30])
    source_filename: Optional[str] = Field(None, examples=["engineering_policy.md"])


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[RetrievedChunk]
    model_used: str = Field(..., examples=["gpt-4o-mini"])
    latency_ms: float = Field(..., examples=[412.5])


# --- LAB 12: STRUCTURED EXTRACTION & TOKEN TELEMETRY SCHEMAS ---
class SupportTicketExtraction(BaseModel):
    customer_name: Optional[str] = Field(None, description="Name of the customer or reporter if mentioned")
    category: Literal["billing", "authentication", "bug_report", "feature_request", "general"] = Field(
        ..., description="Primary classification category of the support request"
    )
    priority: Literal["low", "medium", "high", "critical"] = Field(
        ..., description="Urgency level inferred from business impact and tone"
    )
    sentiment: Literal["positive", "neutral", "frustrated", "angry"] = Field(
        ..., description="Emotional tone detected in the customer message"
    )
    summary: str = Field(..., description="One-sentence executive summary of the core issue")
    action_items: List[str] = Field(
        default_factory=list,
        description="Concrete engineering or support follow-up steps",
    )


class CandidateProfileExtraction(BaseModel):
    full_name: str = Field(..., description="Full name of the candidate")
    total_years_experience: float = Field(..., ge=0, description="Estimated total years of professional experience")
    primary_skills: List[str] = Field(..., description="Normalized technical skills (e.g., Python, FastAPI, SQL, Docker)")
    highest_education: Optional[str] = Field(None, description="Highest degree and institution if mentioned")
    recommended_track: Literal["data_engineering", "cognitive_ai", "backend_platform", "general"] = Field(
        ..., description="Best-fit engineering track based on skill profile"
    )


class TokenUsageTelemetry(BaseModel):
    model_used: str = Field(..., examples=["gpt-4o-mini"])
    prompt_tokens: int = Field(..., examples=[142])
    completion_tokens: int = Field(..., examples=[68])
    total_tokens: int = Field(..., examples=[210])
    latency_ms: float = Field(..., examples=[518.4])


class ExtractionRequest(BaseModel):
    raw_text: str = Field(
        ...,
        min_length=15,
        description="Unstructured text (customer email, support ticket, or resume snippet) to parse into structured JSON",
        examples=[
            "Hi team, this is Karthik from FinServe. Our production API started throwing 401 errors on /users/me right after token refresh, blocking 200 analysts! Please investigate urgently."
        ],
    )
    extraction_type: Literal["support_ticket", "candidate_profile"] = Field(
        default="support_ticket",
        description="Target Pydantic schema used to enforce structured output",
        examples=["support_ticket"],
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Sampling temperature (0.0 recommended for deterministic JSON extraction)",
        examples=[0.0],
    )
    max_tokens: int = Field(
        default=512,
        ge=64,
        le=2048,
        description="Upper bound on generated completion tokens",
        examples=[512],
    )


class ExtractionResponse(BaseModel):
    extraction_type: str
    extracted_data: Dict[str, Any]
    telemetry: TokenUsageTelemetry