import { describe, it, expect } from "vitest";
import { applySSEEvent } from "../App";
import type { Cell, Citation, ResearchTable, SSEEvent } from "../types";

const citation: Citation = {
  chunk_id: "award.md#3",
  filename: "award.md",
  title: "Final Award",
  doc_type: "final_award",
  date: "2021-11-14",
  section_path: ["V. INTEREST"],
  page_start: 12,
  page_end: 12,
  paragraphs: [45],
  citation: "award.md · V. INTEREST · p. 12 · ¶ 45",
  quote: "compound interest",
  excerpt: "45. The Tribunal awards compound interest.",
};

function makeCell(over: Partial<Cell> & Pick<Cell, "id" | "row_id" | "column_id">): Cell {
  return {
    status: "pending",
    attempt: 0,
    ...over,
  };
}

function makeTable(cells: Cell[], over: Partial<ResearchTable> = {}): ResearchTable {
  return {
    id: "tbl_1",
    research_goal: "goal",
    status: "running",
    last_seq: 0,
    rows: [
      { id: "r1", arbitrator_id: "arb1", name: "Row 1" },
      { id: "r2", arbitrator_id: "arb2", name: "Row 2" },
    ],
    columns: [
      { id: "c1", name: "Col 1", description: "", output_type: "short_text", required_evidence: false },
      { id: "c2", name: "Col 2", description: "", output_type: "short_text", required_evidence: false },
    ],
    cells,
    ...over,
  };
}

const r1c1 = { cellId: "cell_r1_c1", rowId: "r1", columnId: "c1" } as const;

describe("applySSEEvent", () => {
  it("marks the matching cell as working on cell_working and records the attempt", () => {
    const table = makeTable([
      makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1" }),
      makeCell({ id: "cell_r1_c2", row_id: "r1", column_id: "c2" }),
    ]);
    const event: SSEEvent = { seq: 1, type: "cell_working", ...r1c1, attempt: 1 };

    const next = applySSEEvent(table, event);

    expect(next.cells[0]).toMatchObject({ status: "working", attempt: 1 });
    // unrelated cell untouched (same reference)
    expect(next.cells[1]).toBe(table.cells[1]);
    expect(next.last_seq).toBe(1);
  });

  it("fills value, confidence, reasoning, and citations on cell_done", () => {
    const table = makeTable([
      makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1", status: "working" }),
      makeCell({ id: "cell_r2_c1", row_id: "r2", column_id: "c1" }),
    ]);
    const event: SSEEvent = {
      seq: 2,
      type: "cell_done",
      ...r1c1,
      value: "the answer",
      confidence: "high",
      reasoning: "because",
      citations: [citation],
    };

    const next = applySSEEvent(table, event);

    expect(next.cells[0]).toMatchObject({
      status: "done",
      value: "the answer",
      confidence: "high",
      reasoning: "because",
      citations: [citation],
    });
    expect(next.cells[1]).toBe(table.cells[1]);
  });

  it("marks the matching cell as failed with its error on cell_failed", () => {
    const table = makeTable([
      makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1", status: "working" }),
    ]);
    const event: SSEEvent = { seq: 3, type: "cell_failed", ...r1c1, error: "RuntimeError: boom" };

    const next = applySSEEvent(table, event);

    expect(next.cells[0]).toMatchObject({ status: "failed", error: "RuntimeError: boom" });
  });

  it("returns a failed cell to pending and clears its error on cell_pending", () => {
    const table = makeTable([
      makeCell({
        id: "cell_r1_c1",
        row_id: "r1",
        column_id: "c1",
        status: "failed",
        attempt: 2,
        error: "RuntimeError: boom",
      }),
    ]);

    const next = applySSEEvent(table, { seq: 4, type: "cell_pending", ...r1c1 });

    expect(next.cells[0]).toMatchObject({ status: "pending", error: null, attempt: 2 });
  });

  it("matches cells by cellId", () => {
    const cells = [
      makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1" }),
      makeCell({ id: "cell_r1_c2", row_id: "r1", column_id: "c2" }),
      makeCell({ id: "cell_r2_c1", row_id: "r2", column_id: "c1" }),
    ];
    const table = makeTable(cells);
    const event: SSEEvent = {
      seq: 1,
      type: "cell_working",
      cellId: "cell_r2_c1",
      rowId: "r2",
      columnId: "c1",
      attempt: 1,
    };

    const next = applySSEEvent(table, event);

    expect(next.cells[0]).toBe(cells[0]);
    expect(next.cells[1]).toBe(cells[1]);
    expect(next.cells[2].status).toBe("working");
    // original table not mutated
    expect(table.cells[2].status).toBe("pending");
  });

  it("updates the table status on table_status", () => {
    const table = makeTable([makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1" })], {
      status: "running",
      last_seq: 9,
    });

    const next = applySSEEvent(table, { seq: 10, type: "table_status", status: "done" });

    expect(next.status).toBe("done");
    expect(next.last_seq).toBe(10);
    expect(next.cells).toBe(table.cells);
  });

  describe("seq dedupe", () => {
    it("ignores events at or below last_seq and returns the same table", () => {
      const table = makeTable(
        [makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1", status: "done", value: "kept" })],
        { last_seq: 5 }
      );

      const stale: SSEEvent = { seq: 4, type: "cell_working", ...r1c1, attempt: 1 };
      const replayed: SSEEvent = { seq: 5, type: "cell_failed", ...r1c1, error: "late" };
      const oldStatus: SSEEvent = { seq: 3, type: "table_status", status: "draft" };

      expect(applySSEEvent(table, stale)).toBe(table);
      expect(applySSEEvent(table, replayed)).toBe(table);
      expect(applySSEEvent(table, oldStatus)).toBe(table);
    });

    it("applies a replayed stream exactly once", () => {
      const table = makeTable([makeCell({ id: "cell_r1_c1", row_id: "r1", column_id: "c1" })]);
      const events: SSEEvent[] = [
        { seq: 1, type: "table_status", status: "running" },
        { seq: 2, type: "cell_working", ...r1c1, attempt: 1 },
        { seq: 3, type: "cell_done", ...r1c1, value: "v1", confidence: "low", citations: [] },
      ];

      // A reconnect replays seq 2..3 after they were already delivered, and a
      // late duplicate of seq 2 would otherwise flip the cell back to working.
      const delivered = [...events, events[1], events[2], events[1]];
      const final = delivered.reduce(applySSEEvent, table);

      expect(final.last_seq).toBe(3);
      expect(final.status).toBe("running");
      expect(final.cells[0]).toMatchObject({ status: "done", value: "v1", attempt: 1 });
    });
  });
});
