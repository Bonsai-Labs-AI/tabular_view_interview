import { ArbitratorDocument, Column, ResearchTable } from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8765";

/** A non-2xx response; `status` tells a missing resource from a server error. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function fail(res: Response): Promise<never> {
  throw new ApiError(res.status, await res.text());
}

export async function proposeColumns(researchGoal: string): Promise<Column[]> {
  const res = await fetch(`${BASE}/tables/propose-columns`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ research_goal: researchGoal }),
  });
  if (!res.ok) await fail(res);
  const data = await res.json();
  return data.columns.map((c: Column & { id?: string }, i: number) => ({
    ...c,
    id: c.id ?? `col_${i + 1}`,
  }));
}

export async function createTable(
  researchGoal: string,
  columns: Column[]
): Promise<ResearchTable> {
  const res = await fetch(`${BASE}/tables`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ research_goal: researchGoal, columns }),
  });
  if (!res.ok) await fail(res);
  return res.json();
}

export async function getTable(tableId: string): Promise<ResearchTable> {
  const res = await fetch(`${BASE}/tables/${tableId}`);
  if (!res.ok) await fail(res);
  return res.json();
}

export async function startTable(tableId: string): Promise<void> {
  const res = await fetch(`${BASE}/tables/${tableId}/start`, { method: "POST" });
  if (!res.ok) await fail(res);
}

export async function retryFailed(
  tableId: string
): Promise<{ status: string; cell_count: number; last_seq: number }> {
  const res = await fetch(`${BASE}/tables/${tableId}/retry-failed`, { method: "POST" });
  if (!res.ok) await fail(res);
  return res.json();
}

/**
 * Stream table events with seq > `after`. On reconnect the browser resends the
 * last received `id:` as Last-Event-ID, so the server resumes from there.
 */
export function openSSE(tableId: string, after: number): EventSource {
  return new EventSource(`${BASE}/tables/${tableId}/events?after=${after}`);
}

export async function listDocuments(arbitratorId: string): Promise<ArbitratorDocument[]> {
  const res = await fetch(
    `${BASE}/documents?arbitrator_id=${encodeURIComponent(arbitratorId)}`
  );
  if (!res.ok) await fail(res);
  return res.json();
}
