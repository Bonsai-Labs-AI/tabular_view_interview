export type OutputType = "short_text" | "long_text" | "boolean" | "number" | "date" | "list";

export interface Column {
  id: string;
  name: string;
  description: string;
  output_type: OutputType;
  required_evidence: boolean;
}

export interface Row {
  id: string;
  arbitrator_id: string;
  name: string;
}

/** A chunk of the arbitrator's document corpus backing a cell answer. */
export interface Citation {
  chunk_id: string;
  filename: string;
  title: string;
  doc_type: string;
  date: string | null;
  section_path: string[];
  page_start: number | null;
  page_end: number | null;
  /** Numbered paragraphs (¶); sub-numbered ones such as "45.1" are strings. */
  paragraphs: (number | string)[];
  /** Human-readable, e.g. "award.md · V. INTEREST · p. 12 · ¶¶ 45–47". */
  citation: string;
  /** Verbatim span of `excerpt`; empty when the model's quote couldn't be verified. */
  quote: string;
  /** Chunk text, capped around the quote. */
  excerpt: string;
}

export interface Cell {
  id: string;
  row_id: string;
  column_id: string;
  status: "pending" | "working" | "done" | "failed";
  /** Number of times a worker has claimed this cell. */
  attempt: number;
  value?: string | null;
  confidence?: "low" | "medium" | "high" | null;
  reasoning?: string | null;
  citations?: Citation[] | null;
  /** Short description of why the cell failed; set only while `status` is "failed". */
  error?: string | null;
}

export type TableStatus = "draft" | "running" | "done";

export interface ResearchTable {
  id: string;
  research_goal: string;
  status: TableStatus;
  /** Sequence number of the latest event reflected in this snapshot. */
  last_seq: number;
  rows: Row[];
  columns: Column[];
  cells: Cell[];
}

/** Fields shared by every event on the table stream. */
interface BaseEvent {
  /** Per-table, strictly increasing; doubles as the SSE `id:`. */
  seq: number;
}

interface BaseCellEvent extends BaseEvent {
  cellId: string;
  rowId: string;
  columnId: string;
}

export interface CellPendingEvent extends BaseCellEvent {
  type: "cell_pending";
}

export interface CellWorkingEvent extends BaseCellEvent {
  type: "cell_working";
  attempt: number;
}

export interface CellDoneEvent extends BaseCellEvent {
  type: "cell_done";
  value: string;
  confidence: "low" | "medium" | "high";
  reasoning?: string | null;
  citations: Citation[];
}

export interface CellFailedEvent extends BaseCellEvent {
  type: "cell_failed";
  error: string;
}

export interface TableStatusEvent extends BaseEvent {
  type: "table_status";
  status: TableStatus;
}

export type CellEvent = CellPendingEvent | CellWorkingEvent | CellDoneEvent | CellFailedEvent;

export type SSEEvent = CellEvent | TableStatusEvent;

export interface ArbitratorDocument {
  id: string;
  arbitrator_id: string;
  doc_type: string;
  filename: string;
  content: string;
}
