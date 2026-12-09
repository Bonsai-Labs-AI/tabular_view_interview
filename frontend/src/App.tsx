import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  createTable,
  getTable,
  proposeColumns,
  retryFailed,
  startTable,
  openSSE,
} from "./api";
import { Cell, CellEvent, Column, ResearchTable, SSEEvent } from "./types";
import ResearchSetup from "./components/ResearchSetup";
import ColumnEditor from "./components/ColumnEditor";
import ResearchTableView from "./components/ResearchTable";

type Phase =
  | { name: "setup" }
  | { name: "proposing" }
  | { name: "editing"; columns: Column[]; researchGoal: string }
  | { name: "creating" }
  | { name: "loading"; tableId: string }
  | { name: "table"; table: ResearchTable };

const TABLE_PARAM = "table";
// Reloading a table after a network or server error backs off up to this.
const MAX_RELOAD_DELAY_MS = 10_000;

function tableIdFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get(TABLE_PARAM);
}

function setTableIdInUrl(tableId: string | null) {
  const url = new URL(window.location.href);
  if (tableId) url.searchParams.set(TABLE_PARAM, tableId);
  else url.searchParams.delete(TABLE_PARAM);
  window.history.replaceState(window.history.state, "", url);
}

function initialPhase(): Phase {
  const tableId = tableIdFromUrl();
  return tableId ? { name: "loading", tableId } : { name: "setup" };
}

export default function App() {
  const [phase, setPhase] = useState<Phase>(initialPhase);
  const [error, setError] = useState<string | null>(null);
  // Keep streaming until this seq is applied, even if the table reads done.
  const [followTo, setFollowTo] = useState<{ tableId: string; seq: number } | null>(null);

  const tableId = phase.name === "table" ? phase.table.id : null;
  const tableStatus = phase.name === "table" ? phase.table.status : null;
  const behind =
    phase.name === "table" &&
    followTo !== null &&
    followTo.tableId === phase.table.id &&
    phase.table.last_seq < followTo.seq;
  const streaming = tableStatus !== null && (tableStatus !== "done" || behind);

  // The stream effect only re-runs when the table or `streaming` changes, so it
  // reads the resume point from a ref rather than depending on every event.
  const lastSeqRef = useRef(0);
  useEffect(() => {
    if (phase.name === "table") lastSeqRef.current = phase.table.last_seq;
  });

  const loadingId = phase.name === "loading" ? phase.tableId : null;
  useEffect(() => {
    if (!loadingId) return;
    let cancelled = false;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;

    const load = (attempt: number) => {
      getTable(loadingId)
        .then((table) => {
          if (cancelled) return;
          setError(null);
          setPhase({ name: "table", table });
        })
        .catch((e) => {
          if (cancelled) return;
          if (e instanceof ApiError && e.status === 404) {
            setTableIdInUrl(null);
            setError(String(e));
            setPhase({ name: "setup" });
            return;
          }
          // The API may be restarting; the URL is the only handle on the
          // table, so keep it and try again.
          setError(`Could not load the table, retrying: ${e}`);
          const delay = Math.min(500 * 2 ** attempt, MAX_RELOAD_DELAY_MS);
          retryTimer = setTimeout(() => load(attempt + 1), delay);
        });
    };
    load(0);

    return () => {
      cancelled = true;
      clearTimeout(retryTimer);
    };
  }, [loadingId]);

  // Keep a stream open until the table is done and caught up to followTo.
  // EventSource reconnects on its own after a dropped connection and resumes
  // from the last `id:` it saw; applySSEEvent drops anything already applied.
  useEffect(() => {
    if (!tableId || !streaming) return;

    const es = openSSE(tableId, lastSeqRef.current);
    es.onmessage = (evt) => {
      const event: SSEEvent = JSON.parse(evt.data);
      setPhase((prev) => {
        if (prev.name !== "table" || prev.table.id !== tableId) return prev;
        const table = applySSEEvent(prev.table, event);
        return table === prev.table ? prev : { name: "table", table };
      });
    };

    return () => {
      es.close();
    };
  }, [tableId, streaming]);

  async function handleGenerate(researchGoal: string) {
    setError(null);
    setPhase({ name: "proposing" });
    try {
      const columns = await proposeColumns(researchGoal);
      setPhase({ name: "editing", columns, researchGoal });
    } catch (e) {
      setError(String(e));
      setPhase({ name: "setup" });
    }
  }

  async function handleApprove(researchGoal: string, columns: Column[]) {
    setError(null);
    setPhase({ name: "creating" });
    try {
      const table = await createTable(researchGoal, columns);
      setTableIdInUrl(table.id);
      setPhase({ name: "table", table });
    } catch (e) {
      setError(String(e));
      setPhase({ name: "setup" });
    }
  }

  async function handleStart(tableId: string) {
    if (phase.name !== "table") return;
    setError(null);
    try {
      await startTable(tableId);
      // The stream is already open for a draft table and will deliver the
      // authoritative table_status; only move off "draft" if it hasn't yet.
      setPhase((prev) =>
        prev.name === "table" && prev.table.id === tableId && prev.table.status === "draft"
          ? { name: "table", table: { ...prev.table, status: "running" } }
          : prev
      );
    } catch (e) {
      setError(String(e));
    }
  }

  async function handleRetryFailed(tableId: string) {
    if (phase.name !== "table") return;
    setError(null);
    try {
      const { last_seq } = await retryFailed(tableId);
      // The retry's events come after everything already committed, which
      // may include a "done" the stream hasn't delivered yet (a cell finishing
      // just as Retry was clicked). Following the stream up to last_seq keeps
      // it open, or reopens it for a done table, until the retry is applied.
      setFollowTo({ tableId, seq: last_seq });
    } catch (e) {
      setError(String(e));
    }
  }

  return (
    <div className="min-h-screen">
      <header className="bg-white border-b border-gray-200 px-6 py-4">
        <h1 className="text-xl font-semibold text-gray-900">Arbitrator Research Table</h1>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8">
        {error && (
          <div className="mb-6 p-4 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">
            {error}
          </div>
        )}

        {(phase.name === "setup" || phase.name === "proposing") && (
          <ResearchSetup
            loading={phase.name === "proposing"}
            onGenerate={handleGenerate}
          />
        )}

        {(phase.name === "editing" || phase.name === "creating") && (
          <ColumnEditor
            researchGoal={phase.name === "editing" ? phase.researchGoal : ""}
            initialColumns={phase.name === "editing" ? phase.columns : []}
            loading={phase.name === "creating"}
            onApprove={handleApprove}
            onBack={() => setPhase({ name: "setup" })}
          />
        )}

        {phase.name === "loading" && (
          <p className="text-sm text-gray-500">Loading table...</p>
        )}

        {phase.name === "table" && (
          <ResearchTableView
            table={phase.table}
            onStart={handleStart}
            onRetryFailed={handleRetryFailed}
          />
        )}
      </main>
    </div>
  );
}

function applyCellEvent(cell: Cell, event: CellEvent): Cell {
  switch (event.type) {
    case "cell_pending":
      return { ...cell, status: "pending", error: null };
    case "cell_working":
      return { ...cell, status: "working", attempt: event.attempt, error: null };
    case "cell_done":
      return {
        ...cell,
        status: "done",
        value: event.value,
        confidence: event.confidence,
        reasoning: event.reasoning ?? cell.reasoning,
        citations: event.citations,
        error: null,
      };
    case "cell_failed":
      return { ...cell, status: "failed", error: event.error };
  }
}

/**
 * Fold one stream event into the table. Events at or below `last_seq` are
 * already reflected (from the snapshot or an earlier delivery) and return the
 * table unchanged.
 */
export function applySSEEvent(table: ResearchTable, event: SSEEvent): ResearchTable {
  if (event.seq <= table.last_seq) return table;

  if (event.type === "table_status") {
    return { ...table, status: event.status, last_seq: event.seq };
  }

  const cells = table.cells.map((cell) =>
    cell.id === event.cellId ? applyCellEvent(cell, event) : cell
  );
  return { ...table, cells, last_seq: event.seq };
}
