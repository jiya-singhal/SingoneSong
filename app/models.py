#  Pydantic request/response schemas
from pydantic import BaseModel, Field
from typing import List, Optional

class UploadResponse(BaseModel):
    audio_id: int
    features: dict

class SearchByRangeRequest(BaseModel):
    ranges: dict
    method: Optional[str] = "cosine"  # or "euclidean"

class SearchByAudioRequest(BaseModel):
    audio_id: int
    method: Optional[str] = "cosine"

class SearchResultItem(BaseModel):
    audio_id: int
    title: Optional[str]
    tags: Optional[str]
    similarity: float  # cosine / transformed distance

class TextSearchResponse(BaseModel):
    results: List[SearchResultItem]
