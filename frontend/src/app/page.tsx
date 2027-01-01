"use client";

import { FormEvent, KeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { ApiError, api } from "@/lib/api";
import type {
  ChunkMetadata,
  ConversationSummary,
  DocScope,
  DocumentSummary,
  MessageItem,
} from "@/lib/types";

const QUICK_PROMPTS = [
  "Summarize my uploaded documents",
  "What are the main topics covered in my files?",
  "List any key metrics, SLAs, or numeric limits in the documents",
];

function formatCitationLabel(c: ChunkMetadata): string {
  const pages = Array.isArray(c.extra?.all_page_numbers)
    ? (c.extra.all_page_numbers as number[])
    : null;
  if (pages && pages.length > 1) {
    return `${c.file_name} • Pages ${pages.join(", ")}`;
  }
  if (c.page_number !== null && c.page_number !== undefined) {
    return `${c.file_name} • Page ${c.page_number}`;
  }
  return c.file_name;
}

function syncUrlConversation(convId: string | null) {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  if (convId) {
    url.searchParams.set("c", convId);
  } else {
    url.searchParams.delete("c");
  }
  window.history.replaceState({}, "", url.toString());
}

function ChatWorkspace() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageItem[]>([]);
  const [question, setQuestion] = useState("");
  const [scope, setScope] = useState<DocScope>("all");
  const [availableDocs, setAvailableDocs] = useState<DocumentSummary[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [docFilterText, setDocFilterText] = useState("");
  const [sending, setSending] = useState(false);
  const [streamStage, setStreamStage] = useState<"idle" | "searching" | "generating">("idle");
  const [loadingThread, setLoadingThread] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openContextMsgId, setOpenContextMsgId] = useState<string | null>(null);
  const [selectedChunkIdx, setSelectedChunkIdx] = useState<number | null>(null);
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const pickerRef = useRef<HTMLDivElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const loadConversations = useCallback(async () => {
    try {
      const res = await api.listConversations();
      setConversations(res.conversations);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load conversations.");
    }
  }, []);

  const loadAvailableDocs = useCallback(async () => {
    try {
      const res = await api.listDocuments();
      setAvailableDocs(res.documents);
    } catch {
      // Non-fatal; user can retry from picker refresh
    }
  }, []);

  const selectConversation = useCallback(async (convId: string) => {
    abortRef.current?.abort();
    setError(null);
    setLoadingThread(true);
    setOpenContextMsgId(null);
    setSelectedChunkIdx(null);
    try {
      const detail = await api.getConversation(convId);
      setActiveConvId(convId);
      setMessages(detail.messages);
      syncUrlConversation(convId);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to open conversation.");
      syncUrlConversation(null);
    } finally {
      setLoadingThread(false);
    }
  }, []);

  useEffect(() => {
    void loadConversations();
    void loadAvailableDocs();
    if (typeof window !== "undefined") {
      const initialConv = new URLSearchParams(window.location.search).get("c");
      if (initialConv) {
        void selectConversation(initialConv);
      }
    }
    return () => {
      abortRef.current?.abort();
    };
  }, [loadConversations, loadAvailableDocs, selectConversation]);

  const scopedDocs = useMemo(() => {
    if (scope === "shared") return availableDocs.filter((d) => d.visibility === "shared");
    if (scope === "private") return availableDocs.filter((d) => d.visibility === "private");
    return availableDocs;
  }, [availableDocs, scope]);

  const filteredPickerDocs = useMemo(() => {
    const q = docFilterText.trim().toLowerCase();
    if (!q) return scopedDocs;
    return scopedDocs.filter((d) => d.file_name.toLowerCase().includes(q));
  }, [scopedDocs, docFilterText]);

  const activeSelectedDocs = useMemo(() => {
    const allowed = new Set(scopedDocs.map((d) => d.doc_id));
    return scopedDocs.filter((d) => selectedDocIds.includes(d.doc_id) && allowed.has(d.doc_id));
  }, [scopedDocs, selectedDocIds]);

  const activeSelectedDocIds = useMemo(
    () => activeSelectedDocs.map((d) => d.doc_id),
    [activeSelectedDocs],
  );

  useEffect(() => {
    setSelectedDocIds((prev) => {
      const allowed = new Set(scopedDocs.map((d) => d.doc_id));
      const next = prev.filter((id) => allowed.has(id));
      return next.length === prev.length ? prev : next;
    });
  }, [scopedDocs]);

  useEffect(() => {
    if (!pickerOpen) return;
    function handleOutsideClick(e: MouseEvent) {
      if (pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
        setPickerOpen(false);
      }
    }
    function handleEscape(e: globalThis.KeyboardEvent) {
      if (e.key === "Escape") setPickerOpen(false);
    }
    document.addEventListener("mousedown", handleOutsideClick);
    document.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutsideClick);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [pickerOpen]);

  function toggleDocSelection(docId: string) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamStage]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [question]);

  function startNewChat() {
    abortRef.current?.abort();
    setSending(false);
    setStreamStage("idle");
    setActiveConvId(null);
    setMessages([]);
    setOpenContextMsgId(null);
    setSelectedChunkIdx(null);
    setError(null);
    syncUrlConversation(null);
  }

  async function handleDeleteConversation(convId: string) {
    try {
      await api.deleteConversation(convId);
      setConversations((prev) => prev.filter((c) => c.id !== convId));
      if (activeConvId === convId) {
        startNewChat();
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete conversation.");
    }
  }

  function jumpToCitation(msgId: string, idx: number) {
    setOpenContextMsgId(msgId);
    setSelectedChunkIdx(idx);
    window.setTimeout(() => {
      const el = document.getElementById(`chunk-${msgId}-${idx}`);
      el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 50);
  }

  async function handleCopyAnswer(msgId: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMsgId(msgId);
      window.setTimeout(() => {
        setCopiedMsgId((curr) => (curr === msgId ? null : curr));
      }, 1500);
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
  }

  async function submitQuestion(rawQuestion: string) {
    const cleaned = rawQuestion.trim();
    if (!cleaned || sending) return;

    setError(null);
    setSending(true);
    setStreamStage("searching");
    setQuestion("");

    const tempUserId = `temp-u-${Date.now()}`;
    const tempAsstId = `temp-a-${Date.now()}`;
    const nowIso = new Date().toISOString();

    const optimisticUser: MessageItem = {
      id: tempUserId,
      role: "user",
      content: cleaned,
      citations: [],
      context_used: [],
      retrieval_scores: [],
      created_at: nowIso,
    };
    const optimisticAsst: MessageItem = {
      id: tempAsstId,
      role: "assistant",
      content: "",
      evidence_found: null,
      citations: [],
      context_used: [],
      retrieval_scores: [],
      created_at: nowIso,
    };
    setMessages((prev) => [...prev, optimisticUser, optimisticAsst]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const finalRes = await api.streamQuery(
        cleaned,
        {
          conversationId: activeConvId,
          scope,
          docIds: activeSelectedDocIds.length > 0 ? activeSelectedDocIds : null,
          signal: controller.signal,
        },
        {
          onMeta: (meta) => {
            setStreamStage(meta.evidence_found ? "generating" : "idle");
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId
                  ? {
                      ...m,
                      evidence_found: meta.evidence_found,
                      rewritten_query: meta.rewritten_query,
                      citations: meta.citations,
                      context_used: meta.context_used,
                      retrieval_scores: meta.retrieval_scores,
                    }
                  : m,
              ),
            );
          },
          onDelta: (delta) => {
            setStreamStage("generating");
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId ? { ...m, content: `${m.content}${delta}` } : m,
              ),
            );
          },
        },
      );

      setMessages((prev) =>
        prev.map((m) => {
          if (m.id === tempUserId) return { ...m, id: finalRes.user_message_id };
          if (m.id === tempAsstId) {
            return {
              id: finalRes.assistant_message_id,
              role: "assistant",
              content: finalRes.answer,
              rewritten_query: finalRes.rewritten_query,
              evidence_found: finalRes.evidence_found,
              citations: finalRes.citations,
              context_used: finalRes.context_used,
              retrieval_scores: finalRes.retrieval_scores,
              telemetry: finalRes.telemetry,
              created_at: new Date().toISOString(),
            };
          }
          return m;
        }),
      );
      setActiveConvId(finalRes.conversation_id);
      syncUrlConversation(finalRes.conversation_id);
      await loadConversations();
    } catch (err) {
      if ((err as Error)?.name === "AbortError") {
        setMessages((prev) =>
          prev.filter((m) => m.id !== tempAsstId || m.content.trim().length > 0),
        );
      } else {
        setMessages((prev) =>
          prev.filter((m) => m.id !== tempUserId && m.id !== tempAsstId),
        );
        setQuestion(cleaned);
        setError(err instanceof ApiError ? err.message : "Streaming query failed.");
      }
    } finally {
      abortRef.current = null;
      setSending(false);
      setStreamStage("idle");
    }
  }

  function handleSend(e: FormEvent) {
    e.preventDefault();
    void submitQuestion(question);
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitQuestion(question);
    }
  }

  return (
    <div className="chat-layout">
      <aside className="chat-sidebar">
        <button type="button" className="btn btn-primary" onClick={startNewChat}>
          + New Conversation
        </button>

        <div className="muted" style={{ fontSize: "0.78rem", textTransform: "uppercase", letterSpacing: "0.05em" }}>
          History ({conversations.length})
        </div>

        <div className="conv-list">
          {conversations.length === 0 ? (
            <div className="muted" style={{ fontSize: "0.85rem" }}>
              No saved chats yet. Ask a question to start.
            </div>
          ) : (
            conversations.map((c) => (
              <div
                key={c.id}
                className={`conv-item ${activeConvId === c.id ? "active" : ""}`}
                onClick={() => void selectConversation(c.id)}
              >
                <span className="conv-title" title={c.title}>
                  {c.title}
                </span>
                <button
                  type="button"
                  className="btn btn-danger"
                  style={{ padding: "2px 7px", fontSize: "0.74rem" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleDeleteConversation(c.id);
                  }}
                  aria-label="Delete conversation"
                >
                  ×
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      <main className="chat-main">
        <div className="chat-header">
          <div>
            <strong>Grounded RAG Chat</strong>
            <span className="muted" style={{ marginLeft: 10, fontSize: "0.84rem" }}>
              Hybrid Dense + BM25 + Cross-Encoder Evidence Gate
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <label htmlFor="scope-select" className="muted" style={{ fontSize: "0.84rem" }}>
              Search Scope:
            </label>
            <select
              id="scope-select"
              className="input"
              style={{ width: "auto", padding: "6px 10px", fontSize: "0.85rem" }}
              value={scope}
              onChange={(e) => setScope(e.target.value as DocScope)}
            >
              <option value="all">All Accessible (Shared + My Private)</option>
              <option value="shared">Shared Knowledge Base Only</option>
              <option value="private">My Private Docs Only</option>
            </select>

            <div className="doc-picker-wrap" ref={pickerRef}>
              <button
                type="button"
                className={`btn ${activeSelectedDocIds.length > 0 ? "btn-primary" : ""}`}
                style={{ padding: "6px 12px", fontSize: "0.85rem" }}
                onClick={() => setPickerOpen((open) => !open)}
              >
                {activeSelectedDocIds.length > 0
                  ? `Docs (${activeSelectedDocIds.length})`
                  : "Filter Docs"}
              </button>

              {pickerOpen && (
                <div className="doc-picker-popover">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <strong style={{ fontSize: "0.86rem" }}>
                      Target Documents ({scopedDocs.length})
                    </strong>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: "3px 8px", fontSize: "0.75rem" }}
                        onClick={() => void loadAvailableDocs()}
                      >
                        Refresh
                      </button>
                      {activeSelectedDocIds.length > 0 && (
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "3px 8px", fontSize: "0.75rem" }}
                          onClick={() => setSelectedDocIds([])}
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>

                  <input
                    type="search"
                    className="input"
                    style={{ padding: "6px 10px", fontSize: "0.82rem" }}
                    placeholder="Filter documents..."
                    value={docFilterText}
                    onChange={(e) => setDocFilterText(e.target.value)}
                  />

                  <div className="doc-picker-list">
                    {filteredPickerDocs.length === 0 ? (
                      <div className="muted" style={{ fontSize: "0.8rem", padding: 6 }}>
                        No documents match this scope/filter.
                      </div>
                    ) : (
                      filteredPickerDocs.map((doc) => {
                        const checked = activeSelectedDocIds.includes(doc.doc_id);
                        return (
                          <label key={doc.doc_id} className="doc-picker-item">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleDocSelection(doc.doc_id)}
                            />
                            <span
                              style={{
                                flex: 1,
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                              title={doc.file_name}
                            >
                              {doc.file_name}
                            </span>
                            <span className="pill" style={{ fontSize: "0.7rem", padding: "2px 6px" }}>
                              {doc.visibility}
                            </span>
                          </label>
                        );
                      })
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="chat-messages">
          {error && <div className="error-box">{error}</div>}

          {loadingThread ? (
            <div className="muted">Loading conversation history...</div>
          ) : messages.length === 0 ? (
            <div className="card" style={{ maxWidth: 720 }}>
              <h2 style={{ marginTop: 0, fontSize: "1.1rem" }}>Ask your indexed documents</h2>
              <p className="muted" style={{ marginBottom: 0, fontSize: "0.92rem" }}>
                Answers stream live and require passing the calibrated Cross-Encoder Evidence Gate.
                Click any inline citation or source chip to inspect the exact retrieved passage.
              </p>
              <div className="quick-prompts">
                {QUICK_PROMPTS.map((promptText) => (
                  <button
                    key={promptText}
                    type="button"
                    className="prompt-chip"
                    onClick={() => void submitQuestion(promptText)}
                  >
                    {promptText}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => {
              if (m.role === "user") {
                return (
                  <div key={m.id} className="msg-bubble msg-user">
                    <div style={{ whiteSpace: "pre-wrap" }}>{m.content}</div>
                  </div>
                );
              }

              const drawerOpen = openContextMsgId === m.id;
              const isStreamingThis = sending && m.id.startsWith("temp-a-");
              return (
                <div key={m.id} className="msg-bubble msg-assistant">
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
                    {m.evidence_found === true ? (
                      <span className="pill pill-ok">Grounded Evidence</span>
                    ) : m.evidence_found === false ? (
                      <span className="pill pill-warn">Evidence Gate Refusal</span>
                    ) : (
                      <span className="pill pill-accent">
                        {streamStage === "searching" ? "Searching index..." : "Generating..."}
                      </span>
                    )}
                    {m.rewritten_query && (
                      <span className="pill pill-accent" title="Contextualized standalone search query">
                        Search query: {m.rewritten_query}
                      </span>
                    )}
                    <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 8 }}>
                      {m.telemetry && (
                        <span className="muted" style={{ fontSize: "0.78rem" }}>
                          {m.telemetry.latency_ms}ms • {m.telemetry.total_tokens} tokens
                        </span>
                      )}
                      {m.content && !isStreamingThis && (
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "2px 8px", fontSize: "0.74rem" }}
                          onClick={() => void handleCopyAnswer(m.id, m.content)}
                        >
                          {copiedMsgId === m.id ? "Copied" : "Copy"}
                        </button>
                      )}
                    </div>
                  </div>

                  {m.content ? (
                    <>
                      <MarkdownMessage
                        content={m.content}
                        citations={m.citations}
                        onCitationClick={(idx) => jumpToCitation(m.id, idx)}
                      />
                      {isStreamingThis && <span className="streaming-cursor" aria-hidden="true" />}
                    </>
                  ) : (
                    <div className="muted" style={{ fontSize: "0.9rem" }}>
                      {streamStage === "searching"
                        ? "Retrieving hybrid chunks and scoring relevance..."
                        : "Drafting grounded answer..."}
                    </div>
                  )}

                  {m.citations.length > 0 && (
                    <div className="citations-row">
                      {m.citations.map((c, idx) => (
                        <button
                          key={`${c.doc_id}-${c.chunk_index}-${idx}`}
                          type="button"
                          className={`citation-chip ${drawerOpen && selectedChunkIdx === idx ? "selected" : ""}`}
                          onClick={() => jumpToCitation(m.id, idx)}
                        >
                          [{idx + 1}] {formatCitationLabel(c)}
                        </button>
                      ))}
                    </div>
                  )}

                  {m.context_used.length > 0 && (
                    <div style={{ marginTop: 10 }}>
                      <button
                        type="button"
                        className="btn"
                        style={{ fontSize: "0.78rem", padding: "4px 10px" }}
                        onClick={() => {
                          setOpenContextMsgId(drawerOpen ? null : m.id);
                          setSelectedChunkIdx(null);
                        }}
                      >
                        {drawerOpen
                          ? "Hide Retrieved Context"
                          : `Inspect Retrieved Context (${m.context_used.length})`}
                      </button>

                      {drawerOpen && (
                        <div className="context-drawer">
                          <strong>Retrieved Context & Relevance Scores</strong>
                          {m.context_used.map((chunkText, idx) => (
                            <div
                              key={idx}
                              id={`chunk-${m.id}-${idx}`}
                              className={`context-chunk ${selectedChunkIdx === idx ? "highlighted" : ""}`}
                            >
                              <div className="muted" style={{ fontSize: "0.76rem", marginBottom: 4 }}>
                                Source [{idx + 1}]
                                {m.citations[idx] ? ` — ${formatCitationLabel(m.citations[idx])}` : ""}
                                {m.retrieval_scores[idx] !== undefined
                                  ? ` • score=${m.retrieval_scores[idx].toFixed(3)}`
                                  : ""}
                              </div>
                              <div>{chunkText}</div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
          <div ref={messagesEndRef} />
        </div>

        {activeSelectedDocs.length > 0 && (
          <div className="active-docs-bar">
            <span className="muted">Searching {activeSelectedDocs.length} selected doc(s):</span>
            {activeSelectedDocs.map((d) => (
              <span key={d.doc_id} className="pill pill-accent">
                {d.file_name}
                <button
                  type="button"
                  onClick={() => toggleDocSelection(d.doc_id)}
                  style={{
                    background: "none",
                    border: "none",
                    cursor: "pointer",
                    padding: 0,
                    marginLeft: 4,
                    color: "#fca5a5",
                  }}
                  aria-label={`Remove ${d.file_name} filter`}
                >
                  ×
                </button>
              </span>
            ))}
            <button
              type="button"
              className="btn"
              style={{ padding: "2px 8px", fontSize: "0.75rem", marginLeft: "auto" }}
              onClick={() => setSelectedDocIds([])}
            >
              Clear Filter
            </button>
          </div>
        )}

        <form className="chat-composer" onSubmit={handleSend}>
          <textarea
            ref={textareaRef}
            rows={1}
            className="input chat-textarea"
            placeholder="Ask a grounded question... (Enter to send, Shift+Enter for new line)"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={sending}
          />
          {sending ? (
            <button
              type="button"
              className="btn btn-danger"
              onClick={() => abortRef.current?.abort()}
            >
              Stop
            </button>
          ) : (
            <button type="submit" className="btn btn-primary" disabled={!question.trim()}>
              Ask
            </button>
          )}
        </form>
      </main>
    </div>
  );
}

export default function HomePage() {
  return <AppShell>{() => <ChatWorkspace />}</AppShell>;
}
