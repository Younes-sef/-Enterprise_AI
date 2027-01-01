export type DocVisibility = "private" | "shared";
export type DocScope = "all" | "shared" | "private";

export interface UserProfile {
  id: string;
  email: string;
  role: "user" | "admin";
  created_at: string;
}

export interface AuthResponse {
  user: UserProfile;
  access_token: string;
  token_type: string;
}

export interface ChunkMetadata {
  doc_id: string;
  source: string;
  file_name: string;
  page_number: number | null;
  chunk_index: number;
  token_count: number;
  checksum: string;
  embedding_model: string;
  created_at: string;
  tenant_id?: string | null;
  extra: Record<string, unknown>;
}

export interface TokenTelemetry {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  latency_ms: number;
}

export interface DocumentSummary {
  doc_id: string;
  file_name: string;
  checksum: string;
  chunk_count: number;
  visibility: DocVisibility;
  owner_id: string | null;
  owner_email: string | null;
  file_size_bytes: number;
  status: string;
  in_sync: boolean;
  has_source_file: boolean;
  created_at: string | null;
  updated_at: string | null;
}

export type JobStatus = "queued" | "processing" | "ready" | "failed";

export interface IngestionJobSummary {
  job_id: string;
  doc_id: string;
  file_name: string;
  visibility: DocVisibility;
  status: JobStatus;
  chunks_indexed: number;
  skipped_unchanged: boolean;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobListResponse {
  jobs: IngestionJobSummary[];
  total_jobs: number;
}

export interface DocumentListResponse {
  documents: DocumentSummary[];
  total_documents: number;
}

export interface IngestResponse {
  file_name: string;
  doc_id: string;
  checksum: string;
  chunks_indexed: number;
  skipped_unchanged: boolean;
  visibility: DocVisibility;
  owner_id: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  conversations: ConversationSummary[];
  total_conversations: number;
}

export interface MessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  rewritten_query?: string | null;
  evidence_found?: boolean | null;
  citations: ChunkMetadata[];
  context_used: string[];
  retrieval_scores: number[];
  telemetry?: TokenTelemetry | null;
  created_at: string;
}

export interface ConversationDetailResponse {
  conversation: ConversationSummary;
  messages: MessageItem[];
}

export interface ScopedRAGResponse {
  query: string;
  answer: string;
  citations: ChunkMetadata[];
  context_used: string[];
  retrieval_scores: number[];
  telemetry: TokenTelemetry;
  evidence_found: boolean;
  conversation_id: string;
  user_message_id: string;
  assistant_message_id: string;
  scope: DocScope;
  rewritten_query?: string | null;
}

export interface StreamMetaEvent {
  conversation_id?: string | null;
  scope: DocScope;
  rewritten_query?: string | null;
  evidence_found: boolean;
  citations: ChunkMetadata[];
  context_used: string[];
  retrieval_scores: number[];
}

export interface ReadyStatus {
  status: "ready" | "degraded";
  reason?: string | null;
}

export interface MismatchedDoc {
  doc_id: string;
  qdrant_chunks: number;
  bm25_chunks: number;
}

export interface SystemInfoResponse {
  status: string;
  degraded: boolean;
  degraded_reason: string | null;
  vector_store_mode: string;
  embedding_model: string;
  reranker_model: string;
  enable_reranking: boolean;
  execution_provider: string;
  llm_provider: string;
  llm_model: string;
  indexed_chunks: number;
  qdrant_points: number | null;
  index_in_sync: boolean;
  mismatched_docs: MismatchedDoc[];
}

export interface MetricsSnapshot {
  http_requests_total: number;
  http_errors_4xx_total: number;
  http_errors_5xx_total: number;
  http_avg_duration_ms: number;
  rag_queries_total: number;
  rag_cache_hits_total: number;
  rag_cache_misses_total: number;
  rag_cache_hit_rate: number;
  rag_evidence_rejections_total: number;
  rag_overview_queries_total: number;
  ingest_commits_total: number;
  ingest_failures_total: number;
  auth_logins_success_total: number;
  auth_logins_failed_total: number;
  runtime_degraded: number;
  indexed_chunks: number;
}

export interface AdminUserSummary {
  id: string;
  email: string;
  role: "user" | "admin";
  token_version: number;
  created_at: string;
}

export interface AdminUserListResponse {
  users: AdminUserSummary[];
  total_users: number;
}
