"""Pydantic models for API requests and responses."""

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(default="ok", description="Service status")
    state: str = Field(..., description="Current client state")
    current_job_id: str | None = Field(default=None, description="Current job ID if busy")
    current_filename: str | None = Field(default=None, description="Current filename if busy")
    progress_percent: float = Field(default=0.0, description="Transcode progress percentage")


class JobStartRequest(BaseModel):
    """Request model for starting a new job."""

    job_id: str = Field(..., min_length=1, description="Unique job identifier")
    filename: str = Field(..., min_length=1, description="Name of the file to transcode")
    original_path: str = Field(..., min_length=1, description="Original path of the file on server")
    file_size: int = Field(..., gt=0, description="Size of the file in bytes")

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        """Validate filename to prevent path traversal and unsafe characters.
        
        Rejects:
        - Path separators (/ and \\)
        - Hidden files (starting with .)
        - Null bytes
        - Filenames that are just whitespace
        """
        if "/" in v or "\\" in v:
            raise ValueError("Filename cannot contain path separators")
        if v.startswith("."):
            raise ValueError("Filename cannot start with a dot")
        if "\x00" in v:
            raise ValueError("Filename cannot contain null bytes")
        if not v.strip():
            raise ValueError("Filename cannot be empty or whitespace")
        return v

    @field_validator("job_id")
    @classmethod
    def validate_job_id(cls, v: str) -> str:
        """Validate job_id is not empty after stripping."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("Job ID cannot be empty or whitespace")
        return stripped


class JobStartResponse(BaseModel):
    """Response model for job start endpoint."""

    accepted: bool = Field(..., description="Whether the job was accepted")
    message: str = Field(..., description="Status message")
