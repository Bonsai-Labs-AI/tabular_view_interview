import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../api", () => ({
  listDocuments: vi.fn(),
}));

import ResearchTableView from "../ResearchTable";
import * as api from "../../api";
import type { ResearchTable, ArbitratorDocument, Citation } from "../../types";

const awardCitation: Citation = {
  chunk_id: "final_award_smith_v_jones.md#12",
  filename: "final_award_smith_v_jones.md",
  title: "Final Award — Smith v Jones",
  doc_type: "final_award",
  date: "2021-11-14",
  section_path: ["V. INTEREST", "B. Rate"],
  page_start: 12,
  page_end: 12,
  paragraphs: [45, 46, 47],
  citation: "final_award_smith_v_jones.md · V. INTEREST > B. Rate · p. 12 · ¶¶ 45–47",
  quote: "awards compound interest",
  excerpt: "45. The Tribunal awards compound interest at LIBOR plus 2%.",
};

const cvCitation: Citation = {
  chunk_id: "cv.md#0",
  filename: "cv.md",
  title: "Curriculum Vitae",
  doc_type: "cv",
  date: null,
  section_path: [],
  page_start: null,
  page_end: null,
  paragraphs: [],
  citation: "cv.md",
  quote: "",
  excerpt: "Educated at Yale.",
};

const table: ResearchTable = {
  id: "tbl_1",
  research_goal: "the goal",
  status: "running",
  last_seq: 6,
  rows: [
    { id: "r1", arbitrator_id: "arb_1", name: "Alice" },
    { id: "r2", arbitrator_id: "arb_2", name: "Bob" },
  ],
  columns: [
    { id: "c1", name: "Background", description: "", output_type: "short_text", required_evidence: false },
    { id: "c2", name: "Cases", description: "", output_type: "long_text", required_evidence: false },
  ],
  cells: [
    { id: "r1_c1", row_id: "r1", column_id: "c1", status: "pending", attempt: 0 },
    {
      id: "r1_c2",
      row_id: "r1",
      column_id: "c2",
      status: "done",
      attempt: 1,
      value: "Notable case Smith v Jones",
      confidence: "high",
      reasoning: "Found in published opinion.",
      citations: [awardCitation, cvCitation],
    },
    { id: "r2_c1", row_id: "r2", column_id: "c1", status: "working", attempt: 1 },
    { id: "r2_c2", row_id: "r2", column_id: "c2", status: "pending", attempt: 0 },
  ],
};

beforeEach(() => {
  vi.clearAllMocks();
});

describe("ResearchTableView", () => {
  it("renders rows x columns grid with status indicators", () => {
    render(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);

    // headers
    expect(screen.getByText("Background")).toBeInTheDocument();
    expect(screen.getByText("Cases")).toBeInTheDocument();

    // rows
    expect(screen.getByText("Alice")).toBeInTheDocument();
    expect(screen.getByText("Bob")).toBeInTheDocument();

    // pending cells render an em-dash placeholder
    const dashes = screen.getAllByText("—");
    expect(dashes.length).toBeGreaterThanOrEqual(2);

    // done cell shows its value and a compact citation count
    expect(screen.getByText(/Notable case Smith v Jones/i)).toBeInTheDocument();
    expect(screen.getByLabelText("2 citations")).toBeInTheDocument();

    // working cell has a spinner. The component uses an <svg class="animate-spin">.
    const spinners = document.querySelectorAll("svg.animate-spin");
    // there is one for the running status button and one for the working cell
    expect(spinners.length).toBeGreaterThanOrEqual(1);
  });

  it("opens the cell detail modal when clicking a done cell", async () => {
    const user = userEvent.setup();
    render(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);

    await user.click(screen.getByText(/Notable case Smith v Jones/i));

    // modal headings
    await waitFor(() => {
      expect(screen.getByText(/^Answer$/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Found in published opinion\./i)).toBeInTheDocument();
    expect(screen.getByText("Citations (2)")).toBeInTheDocument();

    // citation chips with title, section path and quote
    expect(
      screen.getByText("final_award_smith_v_jones.md · ¶¶ 45–47 · p. 12")
    ).toBeInTheDocument();
    expect(screen.getByText("Final Award — Smith v Jones")).toBeInTheDocument();
    expect(screen.getByText("V. INTEREST › B. Rate")).toBeInTheDocument();
    expect(screen.getByText("“awards compound interest”")).toBeInTheDocument();
    expect(screen.getByText("cv.md")).toBeInTheDocument();
  });

  it("opens a citation panel with the excerpt and the quote highlighted", async () => {
    const user = userEvent.setup();
    render(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);

    await user.click(screen.getByText(/Notable case Smith v Jones/i));
    await user.click(screen.getByText("final_award_smith_v_jones.md · ¶¶ 45–47 · p. 12"));

    const panel = await screen.findByRole("dialog", { name: "Citation" });
    expect(within(panel).getByText("Final Award — Smith v Jones")).toBeInTheDocument();
    expect(within(panel).getByText("final award")).toBeInTheDocument();
    expect(within(panel).getByText("2021-11-14")).toBeInTheDocument();
    expect(within(panel).getByText("V. INTEREST › B. Rate")).toBeInTheDocument();
    expect(within(panel).getByText("p. 12 · ¶¶ 45–47")).toBeInTheDocument();

    const mark = panel.querySelector("mark");
    expect(mark).not.toBeNull();
    expect(mark!.textContent).toBe("awards compound interest");
    expect(mark!.parentElement!.textContent).toBe(awardCitation.excerpt);

    // closing the panel keeps the cell modal open
    await user.click(within(panel).getByRole("button", { name: /close citation/i }));
    expect(screen.queryByRole("dialog", { name: "Citation" })).not.toBeInTheDocument();
    expect(screen.getByText(/^Answer$/i)).toBeInTheDocument();
  });

  it("shows a citation without a verified quote unhighlighted", async () => {
    const user = userEvent.setup();
    render(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);

    await user.click(screen.getByText(/Notable case Smith v Jones/i));
    await user.click(screen.getByText("cv.md"));

    const panel = await screen.findByRole("dialog", { name: "Citation" });
    expect(within(panel).getByText("Educated at Yale.")).toBeInTheDocument();
    expect(panel.querySelector("mark")).toBeNull();
    expect(within(panel).queryByText("Date")).not.toBeInTheDocument();
  });

  it("opens the docs modal when clicking the docs button on a row", async () => {
    const docs: ArbitratorDocument[] = [
      { id: "d1", arbitrator_id: "arb_1", doc_type: "cv", filename: "cv.txt", content: "CV content here" },
      { id: "d2", arbitrator_id: "arb_1", doc_type: "bio", filename: "bio.txt", content: "Bio content" },
    ];
    vi.mocked(api.listDocuments).mockResolvedValue(docs);

    const user = userEvent.setup();
    render(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);

    // The docs button has title="View source documents"
    const docsButtons = screen.getAllByTitle(/view source documents/i);
    await user.click(docsButtons[0]);

    await waitFor(() => {
      expect(api.listDocuments).toHaveBeenCalledWith("arb_1");
    });
    await waitFor(() => {
      expect(screen.getByText(/CV content here/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Source documents/i)).toBeInTheDocument();
  });

  it("labels the run button from the table status", () => {
    const { rerender } = render(
      <ResearchTableView table={{ ...table, status: "draft" }} onStart={() => {}} onRetryFailed={() => {}} />
    );
    expect(screen.getByRole("button", { name: "Start Research" })).toBeEnabled();

    rerender(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);
    expect(screen.getByRole("button", { name: /Running/ })).toBeDisabled();

    rerender(
      <ResearchTableView table={{ ...table, status: "done" }} onStart={() => {}} onRetryFailed={() => {}} />
    );
    expect(screen.getByRole("button", { name: "Completed" })).toBeDisabled();
  });

  it("shows a failed cell's error and offers Retry failed", async () => {
    const failedTable: ResearchTable = {
      ...table,
      status: "done",
      cells: table.cells.map((c) =>
        c.id === "r2_c2"
          ? { ...c, status: "failed", attempt: 3, error: "RateLimitError: Rate limit reached" }
          : c
      ),
    };
    const onRetryFailed = vi.fn();
    const user = userEvent.setup();
    render(<ResearchTableView table={failedTable} onStart={() => {}} onRetryFailed={onRetryFailed} />);

    expect(screen.getByText("Error")).toBeInTheDocument();
    expect(screen.getByText("RateLimitError: Rate limit reached")).toBeInTheDocument();
    expect(screen.getByText(/1 failed/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /retry failed/i }));
    expect(onRetryFailed).toHaveBeenCalledWith("tbl_1");
  });

  it("does not offer Retry failed when nothing failed", () => {
    render(<ResearchTableView table={table} onStart={() => {}} onRetryFailed={() => {}} />);
    expect(screen.queryByRole("button", { name: /retry failed/i })).not.toBeInTheDocument();
  });
});
