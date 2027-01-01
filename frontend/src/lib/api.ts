import type {
  AdminUserListResponse,
  AuthResponse,
  ConversationDetailResponse,
  ConversationListResponse,
  DocScope,
  DocVisibility,
  DocumentListResponse,
  DocumentSummary,
  IngestionJobSummary,
  IngestResponse,
  JobListResponse,
  MetricsSnapshot,
  ReadyStatus,
  ScopedRAGResponse,
  StreamMetaEvent,
  SystemInfoResponse,
  UserProfile,
} from "./types";

const CSRF_COOKIE_NAME = "ragflow_csrf";
const SAFE_HTTP_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

export class ApiError extends Error {
  status: number;
  code: string;
  requestId?: string;

  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message);
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (configured) {
    return configured.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined" && window.location.port === "3000") {
    return `http://${window.location.hostname}:8000`;
  }
  return "";
}

function getCookie(name: string): string | null {
  if (typeof document === "undefined") return null;
  const prefix = `${name}=`;
  for (const part of document.cookie.split(";")) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return null;
}

function attachCsrfHeader(headers: Headers, method?: string): void {
  const upper = (method || "GET").toUpperCase();
  if (SAFE_HTTP_METHODS.has(upper)) return;
  const csrf = getCookie(CSRF_COOKIE_NAME);
  if (csrf) {
    headers.set("X-CSRF-Token", csrf);
  }
}

async function request<T>(path: string, init: RequestInit = {}, withAuth = true): Promise<T> {
  const headers = new Headers(init.headers);
  if (withAuth) {
    attachCsrfHeader(headers, init.method);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    ...init,
    credentials: "include",
    headers,
  });

  const text = await res.text();
  let parsed: Record<string, unknown> | null = null;
  try {
    parsed = text ? (JSON.parse(text) as Record<string, unknown>) : null;
  } catch {
    parsed = null;
  }

  if (!res.ok) {
    const errObj = (parsed?.error as Record<string, unknown> | undefined) ?? undefined;
    const message =
      (errObj?.message as string | undefined) ||
      (parsed?.detail as string | undefined) ||
      `Request failed (${res.status})`;
    const code = (errObj?.code as string | undefined) || `http_${res.status}`;
    const reqId = (errObj?.request_id as string | undefined) || res.headers.get("X-Request-ID") || undefined;
    throw new ApiError(res.status, code, message, reqId);
  }

  return (parsed ?? {}) as T;
}

export const api = {
  register(email: string, password: string): Promise<AuthResponse> {
    return request<AuthResponse>(
      "/api/auth/register",
      { method: "POST", body: JSON.stringify({ email, password }) },
      false,
    );
  },

  login(email: string, password: string): Promise<AuthResponse> {
    return request<AuthResponse>(
      "/api/auth/login",
      { method: "POST", body: JSON.stringify({ email, password }) },
      false,
    );
  },

  logout(): Promise<{ status: string }> {
    return request<{ status: string }>("/api/auth/logout", { method: "POST" });
  },

  me(): Promise<UserProfile> {
    return request<UserProfile>("/api/auth/me");
  },

  ready(): Promise<ReadyStatus> {
    return request<ReadyStatus>("/api/ready", {}, false);
  },

  info(): Promise<SystemInfoResponse> {
    return request<SystemInfoResponse>("/api/info");
  },

  metrics(): Promise<MetricsSnapshot> {
    return request<MetricsSnapshot>("/api/metrics");
  },

  adminUsers(): Promise<AdminUserListResponse> {
    return request<AdminUserListResponse>("/api/admin/users");
  },

  revokeUserSessions(userId: string): Promise<{ status: string; user_id: string; token_version: number }> {
    return request<{ status: string; user_id: string; token_version: number }>(
      `/api/admin/users/${encodeURIComponent(userId)}/revoke`,
      { method: "POST" },
    );
  },

  listDocuments(
    visibility?: DocVisibility,
    verifyParity = false,
  ): Promise<DocumentListResponse> {
    const params = new URLSearchParams();
    if (visibility) params.set("visibility", visibility);
    if (verifyParity) params.set("verify_parity", "true");
    const qs = params.toString();
    return request<DocumentListResponse>(`/api/documents${qs ? `?${qs}` : ""}`);
  },

  getDocument(docId: string): Promise<DocumentSummary> {
    return request<DocumentSummary>(`/api/documents/${encodeURIComponent(docId)}`);
  },

  ingestDocument(file: File, visibility: DocVisibility): Promise<IngestResponse> {
    const form = new FormData();
    form.append("file", file);
    form.append("visibility", visibility);
    return request<IngestResponse>("/api/ingest", { method: "POST", body: form });
  },

  ingestDocumentAsync(file: File, visibility: DocVisibility): Promise<IngestionJobSummary> {
    const form = new FormData();
    form.append("file", file);
    form.append("visibility", visibility);
    return request<IngestionJobSummary>("/api/ingest?async=true", {
      method: "POST",
      body: form,
    });
  },

  listJobs(limit = 50): Promise<JobListResponse> {
    return request<JobListResponse>(`/api/jobs?limit=${encodeURIComponent(String(limit))}`);
  },

  getJob(jobId: string): Promise<IngestionJobSummary> {
    return request<IngestionJobSummary>(`/api/jobs/${encodeURIComponent(jobId)}`);
  },

  reindexDocument(docId: string): Promise<IngestResponse> {
    return request<IngestResponse>(
      `/api/documents/${encodeURIComponent(docId)}/reindex`,
      { method: "POST" },
    );
  },

  async downloadDocument(docId: string, fallbackFilename?: string): Promise<void> {
    const res = await fetch(`${getApiBaseUrl()}/api/documents/${encodeURIComponent(docId)}/download`, {
      method: "GET",
      credentials: "include",
    });
    if (!res.ok) {
      const errText = await res.text();
      let parsed: Record<string, unknown> | null = null;
      try {
        parsed = errText ? (JSON.parse(errText) as Record<string, unknown>) : null;
      } catch {
        parsed = null;
      }
      const errObj = (parsed?.error as Record<string, unknown> | undefined) ?? undefined;
      const message =
        (errObj?.message as string | undefined) ||
        (parsed?.detail as string | undefined) ||
        `Download failed (${res.status})`;
      const code = (errObj?.code as string | undefined) || `http_${res.status}`;
      throw new ApiError(res.status, code, message);
    }

    const blob = await res.blob();
    const disposition = res.headers.get("Content-Disposition") || "";
    const matchUtf8 = disposition.match(/filename\*=UTF-8''([^;]+)/i);
    const matchPlain = disposition.match(/filename="([^"]+)"/i) || disposition.match(/filename=([^;]+)/i);
    const resolvedName = matchUtf8
      ? decodeURIComponent(matchUtf8[1])
      : matchPlain
        ? matchPlain[1].trim()
        : fallbackFilename || `${docId}`;

    const blobUrl = URL.createObjectURL(blob);
    try {
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = resolvedName;
      document.body.appendChild(link);
      link.click();
      link.remove();
    } finally {
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
    }
  },

  deleteDocument(docId: string): Promise<{ status: string; doc_id: string }> {
    return request<{ status: string; doc_id: string }>(
      `/api/documents/${encodeURIComponent(docId)}`,
      { method: "DELETE" },
    );
  },

  listConversations(): Promise<ConversationListResponse> {
    return request<ConversationListResponse>("/api/conversations");
  },

  getConversation(conversationId: string): Promise<ConversationDetailResponse> {
    return request<ConversationDetailResponse>(
      `/api/conversations/${encodeURIComponent(conversationId)}`,
    );
  },

  deleteConversation(conversationId: string): Promise<{ status: string; conversation_id: string }> {
    return request<{ status: string; conversation_id: string }>(
      `/api/conversations/${encodeURIComponent(conversationId)}`,
      { method: "DELETE" },
    );
  },

  query(
    question: string,
    options: { conversationId?: string | null; scope?: DocScope; docIds?: string[] | null } = {},
  ): Promise<ScopedRAGResponse> {
    return request<ScopedRAGResponse>("/api/query", {
      method: "POST",
      body: JSON.stringify({
        question,
        conversation_id: options.conversationId ?? null,
        scope: options.scope ?? "all",
        doc_ids: options.docIds && options.docIds.length > 0 ? options.docIds : null,
      }),
    });
  },

  async streamQuery(
    question: string,
    options: {
      conversationId?: string | null;
      scope?: DocScope;
      docIds?: string[] | null;
      signal?: AbortSignal;
    },
    handlers: {
      onMeta?: (meta: StreamMetaEvent) => void;
      onDelta?: (text: string) => void;
      onDone?: (res: ScopedRAGResponse) => void;
    },
  ): Promise<ScopedRAGResponse> {
    const headers = new Headers({
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    });
    attachCsrfHeader(headers, "POST");

    const res = await fetch(`${getApiBaseUrl()}/api/query/stream`, {
      method: "POST",
      credentials: "include",
      headers,
      signal: options.signal,
      body: JSON.stringify({
        question,
        conversation_id: options.conversationId ?? null,
        scope: options.scope ?? "all",
        doc_ids: options.docIds && options.docIds.length > 0 ? options.docIds : null,
      }),
    });

    if (!res.ok) {
      const errText = await res.text();
      let parsed: Record<string, unknown> | null = null;
      try {
        parsed = errText ? (JSON.parse(errText) as Record<string, unknown>) : null;
      } catch {
        parsed = null;
      }
      const errObj = (parsed?.error as Record<string, unknown> | undefined) ?? undefined;
      const message =
        (errObj?.message as string | undefined) ||
        (parsed?.detail as string | undefined) ||
        `Stream request failed (${res.status})`;
      const code = (errObj?.code as string | undefined) || `http_${res.status}`;
      throw new ApiError(res.status, code, message);
    }

    if (!res.body) {
      throw new ApiError(500, "empty_stream", "Streaming response body was unavailable.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalResponse: ScopedRAGResponse | null = null;

    const processBlock = (rawBlock: string) => {
      const normalized = rawBlock.replace(/\r\n/g, "\n").trim();
      if (!normalized) return;

      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of normalized.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice("event:".length).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice("data:".length).trim());
        }
      }
      if (dataLines.length === 0) return;

      const payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
      if (eventName === "meta") {
        handlers.onMeta?.(payload as unknown as StreamMetaEvent);
      } else if (eventName === "delta") {
        const text = typeof payload.text === "string" ? payload.text : "";
        if (text) handlers.onDelta?.(text);
      } else if (eventName === "done") {
        finalResponse = payload as unknown as ScopedRAGResponse;
        handlers.onDone?.(finalResponse);
      } else if (eventName === "error") {
        const status = typeof payload.status_code === "number" ? payload.status_code : 502;
        const detail =
          typeof payload.detail === "string" ? payload.detail : "Streaming query failed.";
        throw new ApiError(status, `http_${status}`, detail);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const normalized = buffer.replace(/\r\n/g, "\n");
      const parts = normalized.split("\n\n");
      buffer = parts.pop() ?? "";
      for (const block of parts) {
        processBlock(block);
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      processBlock(buffer);
    }

    if (!finalResponse) {
      throw new ApiError(502, "incomplete_stream", "Response stream closed before completion.");
    }
    return finalResponse;
  },
};
