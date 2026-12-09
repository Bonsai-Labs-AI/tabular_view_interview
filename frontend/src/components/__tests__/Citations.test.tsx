import { describe, it, expect } from "vitest";
import { render } from "@testing-library/react";
import { citationLabel, formatPages, formatParagraphs, HighlightedExcerpt } from "../Citations";
import type { Citation } from "../../types";

describe("citation formatting", () => {
  it("compresses paragraph runs like the backend", () => {
    expect(formatParagraphs([])).toBe("");
    expect(formatParagraphs([45])).toBe("¶ 45");
    expect(formatParagraphs([45, 46, 47, 52])).toBe("¶¶ 45–47, 52");
    expect(formatParagraphs([45, "45.1", 46])).toBe("¶¶ 45, 45.1, 46");
  });

  it("formats single pages and page ranges", () => {
    expect(formatPages({ page_start: null, page_end: null })).toBe("");
    expect(formatPages({ page_start: 12, page_end: 12 })).toBe("p. 12");
    expect(formatPages({ page_start: 12, page_end: 14 })).toBe("pp. 12–14");
  });

  it("builds a compact chip label, skipping missing parts", () => {
    const base = {
      chunk_id: "x#0", title: "T", doc_type: "award", date: null, section_path: [],
      citation: "", quote: "", excerpt: "",
    };
    const full: Citation = { ...base, filename: "final_award_x.md", paragraphs: [45, 46, 47], page_start: 12, page_end: 12 };
    const bare: Citation = { ...base, filename: "cv.md", paragraphs: [], page_start: null, page_end: null };
    expect(citationLabel(full)).toBe("final_award_x.md · ¶¶ 45–47 · p. 12");
    expect(citationLabel(bare)).toBe("cv.md");
  });
});

describe("HighlightedExcerpt", () => {
  it("highlights the quote, falling back to a case-insensitive match", () => {
    const { container } = render(
      <HighlightedExcerpt excerpt="The Tribunal Awards interest." quote="awards interest" />
    );
    expect(container.querySelector("mark")!.textContent).toBe("Awards interest");
  });

  it("renders the excerpt plainly when the quote is absent", () => {
    const { container } = render(<HighlightedExcerpt excerpt="Plain text." quote="missing" />);
    expect(container.querySelector("mark")).toBeNull();
    expect(container.textContent).toBe("Plain text.");
  });
});
