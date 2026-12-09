import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, waitFor, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { mockEventSourceInstances } from "../test/setup";
import type { Column, ResearchTable } from "../types";

vi.mock("../api", async (importOriginal) => ({
  ApiError: (await importOriginal<typeof import("../api")>()).ApiError,
  proposeColumns: vi.fn(),
  createTable: vi.fn(),
  getTable: vi.fn(),
  startTable: vi.fn(),
  retryFailed: vi.fn(),
  openSSE: vi.fn((tableId: string, after: number) => new (globalThis as unknown as {
    EventSource: new (url: string) => EventSource;
  }).EventSource(`http://test/tables/${tableId}/events?after=${after}`)),
  listDocuments: vi.fn().mockResolvedValue([]),
}));

import App from "../App";
import * as api from "../api";

const sampleColumns: Column[] = [
  {
    id: "col_1",
    name: "Background",
    description: "Career background",
    output_type: "short_text",
    required_evidence: false,
  },
];

const sampleTable: ResearchTable = {
  id: "tbl_xyz",
  research_goal: "goal",
  status: "draft",
  last_seq: 0,
  rows: [{ id: "r1", arbitrator_id: "arb1", name: "Row 1" }],
  columns: sampleColumns,
  cells: [{ id: "cell_r1_col_1", row_id: "r1", column_id: "col_1", status: "pending", attempt: 0 }],
};

const cellIds = { cellId: "cell_r1_col_1", rowId: "r1", columnId: "col_1" };

function tableWith(over: Partial<ResearchTable>): ResearchTable {
  return { ...sampleTable, ...over };
}

async function createDraftTable(user: ReturnType<typeof userEvent.setup>) {
  vi.mocked(api.proposeColumns).mockResolvedValue(sampleColumns);
  vi.mocked(api.createTable).mockResolvedValue(sampleTable);
  vi.mocked(api.startTable).mockResolvedValue(undefined);

  const { unmount } = render(<App />);
  await user.click(screen.getByRole("button", { name: /generate columns/i }));
  await screen.findByRole("button", { name: /approve & create table/i });
  await user.click(screen.getByRole("button", { name: /approve & create table/i }));
  const startBtn = await screen.findByRole("button", { name: /start research/i });
  return { startBtn, unmount };
}

beforeEach(() => {
  vi.clearAllMocks();
  window.history.replaceState(null, "", "/");
});

afterEach(() => {
  window.history.replaceState(null, "", "/");
});

describe("App", () => {
  it("renders the setup phase initially", () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: /arbitrator research table/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /generate columns/i })).toBeInTheDocument();
    expect(api.getTable).not.toHaveBeenCalled();
  });

  it("clicking Generate Columns calls proposeColumns and transitions to editing", async () => {
    const user = userEvent.setup();
    vi.mocked(api.proposeColumns).mockResolvedValue(sampleColumns);

    render(<App />);

    await user.click(screen.getByRole("button", { name: /generate columns/i }));

    await waitFor(() => {
      expect(api.proposeColumns).toHaveBeenCalledTimes(1);
    });
    // editing phase shows column name input + Approve button
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /approve & create table/i })).toBeInTheDocument();
    });
    expect(screen.getByDisplayValue("Background")).toBeInTheDocument();
  });

  it("puts the created table's id in the URL", async () => {
    const user = userEvent.setup();
    await createDraftTable(user);

    expect(new URLSearchParams(window.location.search).get("table")).toBe("tbl_xyz");
  });

  it("closes the EventSource when the component unmounts while running", async () => {
    const user = userEvent.setup();
    const { startBtn, unmount } = await createDraftTable(user);

    await user.click(startBtn);
    await waitFor(() => {
      expect(api.startTable).toHaveBeenCalledWith("tbl_xyz");
    });
    await screen.findByRole("button", { name: /running/i });

    // One stream for the table's lifetime: starting does not reopen it.
    expect(mockEventSourceInstances.length).toBe(1);
    expect(api.openSSE).toHaveBeenCalledWith("tbl_xyz", 0);

    const es = mockEventSourceInstances[0];
    expect(es.close).not.toHaveBeenCalled();

    unmount();

    expect(es.close).toHaveBeenCalledTimes(1);
  });

  it("applies SSE events from the EventSource to update cells", async () => {
    const user = userEvent.setup();
    await user.click((await createDraftTable(user)).startBtn);

    await waitFor(() => {
      expect(mockEventSourceInstances.length).toBe(1);
    });
    const es = mockEventSourceInstances[0];

    act(() => {
      es.emit({
        seq: 1,
        type: "cell_done",
        ...cellIds,
        value: "Strong civil-law background",
        confidence: "high",
        citations: [],
      });
    });

    await waitFor(() => {
      expect(screen.getByText(/strong civil-law background/i)).toBeInTheDocument();
    });
  });

  it("keeps the EventSource open on error so the browser can reconnect", async () => {
    const user = userEvent.setup();
    await user.click((await createDraftTable(user)).startBtn);
    await waitFor(() => {
      expect(mockEventSourceInstances.length).toBe(1);
    });
    const es = mockEventSourceInstances[0];

    act(() => {
      es.emitError();
    });

    expect(es.close).not.toHaveBeenCalled();
  });

  it("ignores stream events it has already applied", async () => {
    window.history.replaceState(null, "", "/?table=tbl_xyz");
    vi.mocked(api.getTable).mockResolvedValue(
      tableWith({
        status: "running",
        last_seq: 4,
        cells: [
          {
            id: "cell_r1_col_1",
            row_id: "r1",
            column_id: "col_1",
            status: "done",
            attempt: 1,
            value: "From the snapshot",
            confidence: "high",
            citations: [],
          },
        ],
      })
    );

    render(<App />);
    await screen.findByText("From the snapshot");
    await waitFor(() => {
      expect(mockEventSourceInstances.length).toBe(1);
    });
    const es = mockEventSourceInstances[0];

    // seq 3 predates the snapshot; applying it would show a spinner again.
    act(() => {
      es.emit({ seq: 3, type: "cell_working", ...cellIds, attempt: 1 });
    });

    expect(screen.getByText("From the snapshot")).toBeInTheDocument();
    expect(document.querySelectorAll("td svg.animate-spin").length).toBe(0);
  });

  it("table_status drives the header and closes the stream once done", async () => {
    const user = userEvent.setup();
    await createDraftTable(user);
    await waitFor(() => {
      expect(mockEventSourceInstances.length).toBe(1);
    });
    const es = mockEventSourceInstances[0];

    act(() => {
      es.emit({ seq: 1, type: "table_status", status: "running" });
    });
    expect(await screen.findByRole("button", { name: /running/i })).toBeDisabled();

    act(() => {
      es.emit({
        seq: 2,
        type: "cell_done",
        ...cellIds,
        value: "Answer",
        confidence: "medium",
        citations: [],
      });
      es.emit({ seq: 3, type: "table_status", status: "done" });
    });

    expect(await screen.findByRole("button", { name: /completed/i })).toBeDisabled();
    expect(es.close).toHaveBeenCalledTimes(1);
    expect(mockEventSourceInstances.length).toBe(1);
  });

  describe("restoring from the URL", () => {
    it("loads the table named in ?table= and resumes the stream from last_seq", async () => {
      window.history.replaceState(null, "", "/?table=tbl_xyz");
      vi.mocked(api.getTable).mockResolvedValue(
        tableWith({
          status: "running",
          last_seq: 7,
          cells: [
            {
              id: "cell_r1_col_1",
              row_id: "r1",
              column_id: "col_1",
              status: "done",
              attempt: 1,
              value: "Restored answer",
              confidence: "high",
              citations: [],
            },
          ],
        })
      );

      render(<App />);

      expect(screen.queryByRole("button", { name: /generate columns/i })).not.toBeInTheDocument();
      expect(await screen.findByText("Restored answer")).toBeInTheDocument();
      expect(api.getTable).toHaveBeenCalledWith("tbl_xyz");
      expect(api.openSSE).toHaveBeenCalledWith("tbl_xyz", 7);
      expect(mockEventSourceInstances[0].url).toContain("after=7");
      expect(screen.getByRole("button", { name: /running/i })).toBeDisabled();
    });

    it("does not open a stream for a table that is already done", async () => {
      window.history.replaceState(null, "", "/?table=tbl_xyz");
      vi.mocked(api.getTable).mockResolvedValue(tableWith({ status: "done", last_seq: 12 }));

      render(<App />);

      expect(await screen.findByRole("button", { name: /completed/i })).toBeInTheDocument();
      expect(api.openSSE).not.toHaveBeenCalled();
    });

    it("falls back to setup and clears the URL when the table does not exist", async () => {
      window.history.replaceState(null, "", "/?table=missing");
      vi.mocked(api.getTable).mockRejectedValue(new api.ApiError(404, "Table not found"));

      render(<App />);

      expect(await screen.findByText(/table not found/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /generate columns/i })).toBeInTheDocument();
      expect(window.location.search).toBe("");
    });

    it("keeps the table in the URL and retries while the API is unreachable", async () => {
      window.history.replaceState(null, "", "/?table=tbl_xyz");
      vi.mocked(api.getTable)
        .mockRejectedValueOnce(new TypeError("Failed to fetch"))
        .mockRejectedValueOnce(new api.ApiError(502, "Bad Gateway"))
        .mockResolvedValue(tableWith({ status: "running", last_seq: 3 }));

      render(<App />);

      expect(await screen.findByText(/could not load the table, retrying/i)).toBeInTheDocument();
      expect(new URLSearchParams(window.location.search).get("table")).toBe("tbl_xyz");
      expect(screen.queryByRole("button", { name: /generate columns/i })).not.toBeInTheDocument();

      expect(await screen.findByRole("button", { name: /running/i }, { timeout: 4000 })).toBeDisabled();
      expect(api.getTable).toHaveBeenCalledTimes(3);
      expect(screen.queryByText(/could not load the table/i)).not.toBeInTheDocument();
      expect(new URLSearchParams(window.location.search).get("table")).toBe("tbl_xyz");
    });
  });

  it("shows failed cells' errors and retries them", async () => {
    window.history.replaceState(null, "", "/?table=tbl_xyz");
    vi.mocked(api.getTable).mockResolvedValue(
      tableWith({
        status: "done",
        last_seq: 9,
        cells: [
          {
            id: "cell_r1_col_1",
            row_id: "r1",
            column_id: "col_1",
            status: "failed",
            attempt: 3,
            error: "APITimeoutError: Request timed out.",
          },
        ],
      })
    );
    vi.mocked(api.retryFailed).mockResolvedValue({ status: "retrying", cell_count: 1, last_seq: 11 });
    const user = userEvent.setup();

    render(<App />);

    expect(await screen.findByText("APITimeoutError: Request timed out.")).toBeInTheDocument();
    expect(api.openSSE).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: /retry failed/i }));

    expect(api.retryFailed).toHaveBeenCalledWith("tbl_xyz");
    // The done table had no stream; retrying resumes one from where it left off.
    await waitFor(() => {
      expect(api.openSSE).toHaveBeenCalledWith("tbl_xyz", 9);
    });
    const es = mockEventSourceInstances[0];

    act(() => {
      es.emit({ seq: 10, type: "cell_pending", ...cellIds });
      es.emit({ seq: 11, type: "table_status", status: "running" });
    });

    await waitFor(() => {
      expect(screen.queryByText("APITimeoutError: Request timed out.")).not.toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /retry failed/i })).not.toBeInTheDocument();
  });

  it("keeps following the stream when a retry lands just as the table finishes", async () => {
    // A cell is still working and another has failed. The working cell
    // finishes (seq 6 cell_done, seq 7 table done) while the user clicks
    // Retry failed (seq 8 cell_pending, seq 9 table running); the POST
    // resolves before the stream delivers 6 and 7.
    window.history.replaceState(null, "", "/?table=tbl_xyz");
    const failed = {
      id: "cell_failed",
      row_id: "r1",
      column_id: "col_2",
      status: "failed" as const,
      attempt: 1,
      error: "RuntimeError: boom",
    };
    vi.mocked(api.getTable).mockResolvedValue(
      tableWith({
        status: "running",
        last_seq: 5,
        columns: [...sampleColumns, { ...sampleColumns[0], id: "col_2", name: "Specialty" }],
        cells: [{ ...sampleTable.cells[0], status: "working", attempt: 1 }, failed],
      })
    );
    vi.mocked(api.retryFailed).mockResolvedValue({ status: "retrying", cell_count: 1, last_seq: 9 });
    const user = userEvent.setup();

    render(<App />);
    expect(await screen.findByText("RuntimeError: boom")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /retry failed/i }));
    expect(api.retryFailed).toHaveBeenCalledWith("tbl_xyz");

    const es = mockEventSourceInstances[0];
    act(() => {
      es.emit({ seq: 6, type: "cell_done", ...cellIds, value: "Answer", confidence: "high", citations: [] });
      es.emit({ seq: 7, type: "table_status", status: "done" });
    });
    expect(es.close).not.toHaveBeenCalled();

    act(() => {
      es.emit({ seq: 8, type: "cell_pending", cellId: "cell_failed", rowId: "r1", columnId: "col_2" });
      es.emit({ seq: 9, type: "table_status", status: "running" });
    });

    expect(await screen.findByRole("button", { name: /running/i })).toBeDisabled();
    expect(screen.queryByText("RuntimeError: boom")).not.toBeInTheDocument();
    expect(es.close).not.toHaveBeenCalled();
    expect(mockEventSourceInstances.length).toBe(1);

    // The retried cell finishes; now the stream closes.
    act(() => {
      es.emit({ seq: 10, type: "cell_done", cellId: "cell_failed", rowId: "r1", columnId: "col_2",
        value: "Second answer", confidence: "high", citations: [] });
      es.emit({ seq: 11, type: "table_status", status: "done" });
    });
    expect(await screen.findByRole("button", { name: /completed/i })).toBeDisabled();
    expect(es.close).toHaveBeenCalledTimes(1);
  });

  it("hides Retry failed when no cell has failed", async () => {
    const user = userEvent.setup();
    await createDraftTable(user);

    expect(screen.queryByRole("button", { name: /retry failed/i })).not.toBeInTheDocument();
  });
});

