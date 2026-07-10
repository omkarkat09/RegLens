from pydantic import BaseModel, Field
from typing import Optional

class IngestionPathRequest(BaseModel):
    file_path: str = Field(..., description="Absolute local path to the PDF file.")
    reg_name: Optional[str] = Field(None, description="Regulation name (inferred from file name if omitted).")
    reg_date: Optional[str] = Field(None, description="Regulation publication date as YYYY-MM-DD (inferred if omitted).")

class IngestionResponse(BaseModel):
    message: str
    chunks_count: int
    reg_name: str
    date: str
