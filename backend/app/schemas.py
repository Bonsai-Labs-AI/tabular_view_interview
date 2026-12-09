from typing import Optional, List, Union
from pydantic import BaseModel


class ProposeColumnsRequest(BaseModel):
    research_goal: str


class ColumnDef(BaseModel):
    name: str
    description: str
    output_type: str
    required_evidence: bool = False


class ProposeColumnsResponse(BaseModel):
    columns: List[ColumnDef]


class ApprovedColumn(BaseModel):
    name: str
    description: str
    output_type: str
    required_evidence: bool = False


class CreateTableRequest(BaseModel):
    research_goal: str
    columns: List[ApprovedColumn]


class ColumnOut(BaseModel):
    id: str
    name: str
    description: str
    output_type: str
    required_evidence: bool

    model_config = {"from_attributes": True}


class RowOut(BaseModel):
    id: str
    arbitrator_id: str
    name: str

    model_config = {"from_attributes": True}


class Citation(BaseModel):
    """A chunk of the arbitrator's corpus backing a cell answer.

    Resolved server-side from the chunks retrieved during the cell's run,
    so the UI can render it without fetching the document.
    """
    chunk_id: str
    filename: str
    title: str
    doc_type: str
    date: Optional[str] = None
    section_path: List[str] = []
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    paragraphs: List[Union[int, str]] = []
    citation: str  # human-readable, e.g. "award.md · V. INTEREST · p. 12 · ¶¶ 45–47"
    quote: str = ""  # verbatim span of the chunk; empty if the model's quote didn't match
    excerpt: str = ""  # chunk text, capped around the quote


class CellOut(BaseModel):
    id: str
    row_id: str
    column_id: str
    status: str
    value: Optional[str] = None
    confidence: Optional[str] = None
    reasoning: Optional[str] = None
    citations: Optional[List[Citation]] = None
    attempt: int = 0
    error: Optional[str] = None

    model_config = {"from_attributes": True}


class TableOut(BaseModel):
    id: str
    research_goal: str
    status: str
    last_seq: int = 0
    rows: List[RowOut]
    columns: List[ColumnOut]
    cells: List[CellOut]


class RenameColumnRequest(BaseModel):
    name: str


class DocumentOut(BaseModel):
    id: str
    arbitrator_id: str
    doc_type: str
    filename: str
    content: str

    model_config = {"from_attributes": True}
