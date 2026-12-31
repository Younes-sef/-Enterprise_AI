"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChunkMetadata } from "@/lib/types";

interface MarkdownMessageProps {
  content: string;
  citations?: ChunkMetadata[];
  onCitationClick?: (citationIdx: number) => void;
}

const SOURCE_TAG_RE = /\[Source:\s*([^,\]]+?)(?:,\s*Pages?:\s*([0-9,\s]+))?\]/gi;

function findCitationIndex(
  citations: ChunkMetadata[],
  fileName: string,
  pagesRaw?: string,
): number {
  const cleanFile = fileName.trim().toLowerCase();
  const targetPage = pagesRaw
    ? Number.parseInt(pagesRaw.split(",")[0]?.trim() ?? "", 10)
    : Number.NaN;

  if (!Number.isNaN(targetPage)) {
    const exact = citations.findIndex((c) => {
      if (c.file_name.toLowerCase() !== cleanFile) return false;
      if (c.page_number === targetPage) return true;
      const extraPages = Array.isArray(c.extra?.all_page_numbers)
        ? (c.extra.all_page_numbers as number[])
        : [];
      return extraPages.includes(targetPage);
    });
    if (exact !== -1) return exact;
  }

  return citations.findIndex((c) => c.file_name.toLowerCase() === cleanFile);
}

function linkifyCitations(text: string, citations: ChunkMetadata[]): string {
  if (!citations.length) return text;
  return text.replace(SOURCE_TAG_RE, (fullMatch, fileName: string, pagesRaw?: string) => {
    const idx = findCitationIndex(citations, fileName, pagesRaw);
    if (idx < 0) return fullMatch;
    const label = pagesRaw ? `${fileName.trim()} p.${pagesRaw.trim()}` : fileName.trim();
    return `[${label}](#cite-${idx})`;
  });
}

export function MarkdownMessage({
  content,
  citations = [],
  onCitationClick,
}: MarkdownMessageProps) {
  const processed = linkifyCitations(content, citations);

  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a({ href, children }) {
            if (href?.startsWith("#cite-") && onCitationClick) {
              const idx = Number.parseInt(href.slice("#cite-".length), 10);
              return (
                <button
                  type="button"
                  className="inline-cite-badge"
                  onClick={() => {
                    if (!Number.isNaN(idx)) onCitationClick(idx);
                  }}
                >
                  {children}
                </button>
              );
            }
            return (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            );
          },
        }}
      >
        {processed}
      </ReactMarkdown>
    </div>
  );
}
