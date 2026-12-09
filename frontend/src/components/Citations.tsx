import { useEffect } from "react";
import { Citation } from "../types";

/** [45, 46, 47, 52] -> "¶¶ 45–47, 52"; [45] -> "¶ 45". Mirrors the backend chunker. */
export function formatParagraphs(paragraphs: (number | string)[]): string {
  if (paragraphs.length === 0) return "";
  const labels: string[] = [];
  let run: [number, number] | null = null;
  const closeRun = (r: [number, number] | null) => {
    if (r) labels.push(r[0] === r[1] ? `${r[0]}` : `${r[0]}–${r[1]}`);
  };
  for (const p of paragraphs) {
    if (typeof p === "number" && run !== null && p === run[1] + 1) {
      run = [run[0], p];
      continue;
    }
    closeRun(run);
    if (typeof p === "number") {
      run = [p, p];
    } else {
      run = null;
      labels.push(p);
    }
  }
  closeRun(run);
  return `${paragraphs.length === 1 ? "¶" : "¶¶"} ${labels.join(", ")}`;
}

export function formatPages(c: Pick<Citation, "page_start" | "page_end">): string {
  if (c.page_start == null) return "";
  if (c.page_end == null || c.page_end === c.page_start) return `p. ${c.page_start}`;
  return `pp. ${c.page_start}–${c.page_end}`;
}

/** Compact chip label: "final_award_x.md · ¶¶ 45–47 · p. 12". */
export function citationLabel(c: Citation): string {
  return [c.filename, formatParagraphs(c.paragraphs), formatPages(c)].filter(Boolean).join(" · ");
}

export function CitationCount({ count }: { count: number }) {
  if (count === 0) return null;
  const label = `${count} citation${count === 1 ? "" : "s"}`;
  return (
    <span
      className="ml-auto flex-shrink-0 inline-flex items-center gap-0.5 text-[10px] text-gray-400"
      title={label}
      aria-label={label}
    >
      <svg className="w-3 h-3" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
        <path d="M4 3a2 2 0 012-2h5.586A2 2 0 0113 1.586L16.414 5A2 2 0 0117 6.414V17a2 2 0 01-2 2H6a2 2 0 01-2-2V3zm3 6a1 1 0 000 2h6a1 1 0 100-2H7zm0 4a1 1 0 100 2h6a1 1 0 100-2H7z" />
      </svg>
      {count}
    </span>
  );
}

export function CitationList({
  citations,
  onSelect,
}: {
  citations: Citation[];
  onSelect: (c: Citation) => void;
}) {
  return (
    <ul className="space-y-2">
      {citations.map((c, i) => (
        <li key={`${c.chunk_id}-${i}`}>
          <button
            onClick={() => onSelect(c)}
            className="w-full text-left rounded-lg border border-gray-200 px-3 py-2 hover:border-blue-300 hover:bg-blue-50/50"
          >
            <span className="inline-block text-xs font-medium bg-blue-50 text-blue-700 rounded-full px-2 py-0.5">
              {citationLabel(c)}
            </span>
            <span className="block text-sm text-gray-800 mt-1">{c.title}</span>
            {c.section_path.length > 0 && (
              <span className="block text-xs text-gray-500">{c.section_path.join(" › ")}</span>
            )}
            {c.quote && (
              <span className="block text-xs text-gray-600 italic mt-1 border-l-2 border-gray-200 pl-2">
                “{c.quote}”
              </span>
            )}
          </button>
        </li>
      ))}
    </ul>
  );
}

/** Excerpt with the first occurrence of `quote` wrapped in <mark>. */
export function HighlightedExcerpt({ excerpt, quote }: { excerpt: string; quote: string }) {
  let start = quote ? excerpt.indexOf(quote) : -1;
  if (start < 0 && quote) start = excerpt.toLowerCase().indexOf(quote.toLowerCase());
  const className = "whitespace-pre-wrap text-sm text-gray-800 leading-relaxed";
  if (start < 0) return <p className={className}>{excerpt}</p>;
  const end = start + quote.length;
  return (
    <p className={className}>
      {excerpt.slice(0, start)}
      <mark className="bg-yellow-200 rounded px-0.5">{excerpt.slice(start, end)}</mark>
      {excerpt.slice(end)}
    </p>
  );
}

export function CitationPanel({ citation, onClose }: { citation: Citation; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const location = [formatPages(citation), formatParagraphs(citation.paragraphs)]
    .filter(Boolean)
    .join(" · ");
  const fields: [string, string][] = [
    ["Document", citation.filename],
    ["Type", citation.doc_type.replace(/_/g, " ")],
    ["Date", citation.date ?? ""],
    ["Section", citation.section_path.join(" › ")],
    ["Location", location],
  ];

  return (
    <div
      className="fixed inset-0 bg-black/20 flex justify-end z-[60]"
      onClick={(e) => {
        // Close only the panel, not the cell modal underneath.
        e.stopPropagation();
        onClose();
      }}
    >
      <aside
        role="dialog"
        aria-label="Citation"
        className="bg-white w-full max-w-md h-full shadow-xl flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-gray-100 flex items-start justify-between gap-4">
          <div>
            <p className="text-xs text-gray-500">Citation</p>
            <h3 className="font-semibold text-gray-900">{citation.title}</h3>
          </div>
          <button onClick={onClose} aria-label="Close citation" className="text-gray-400 hover:text-gray-600">
            <svg className="w-5 h-5" viewBox="0 0 20 20" fill="currentColor">
              <path fillRule="evenodd" d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z" clipRule="evenodd" />
            </svg>
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
          <dl className="grid grid-cols-[6rem_1fr] gap-x-3 gap-y-1.5 text-sm">
            {fields
              .filter(([, value]) => value)
              .map(([label, value]) => (
                <div key={label} className="contents">
                  <dt className="text-gray-500">{label}</dt>
                  <dd className="text-gray-800 break-words">{value}</dd>
                </div>
              ))}
          </dl>

          <div>
            <p className="text-sm font-medium text-gray-700 mb-2">Excerpt</p>
            <div className="rounded-lg bg-gray-50 border border-gray-100 p-4">
              <HighlightedExcerpt excerpt={citation.excerpt} quote={citation.quote} />
            </div>
          </div>
        </div>
      </aside>
    </div>
  );
}
