"use client";

import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ApiError, api } from "@/lib/api";
import type {
  AdminUserSummary,
  MetricsSnapshot,
  SystemInfoResponse,
  UserProfile,
} from "@/lib/types";

function SystemDiagnostics({ currentUser }: { currentUser: UserProfile }) {
  const [info, setInfo] = useState<SystemInfoResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsSnapshot | null>(null);
  const [users, setUsers] = useState<AdminUserSummary[]>([]);
  const [reindexingId, setReindexingId] = useState<string | null>(null);
  const [revokingId, setRevokingId] = useState<string | null>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [data, metricsData] = await Promise.all([api.info(), api.metrics()]);
      setInfo(data);
      setMetrics(metricsData);
      if (currentUser.role === "admin") {
        const usersRes = await api.adminUsers().catch(() => null);
        if (usersRes) setUsers(usersRes.users);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load system diagnostics.");
    } finally {
      setLoading(false);
    }
  }, [currentUser.role]);

  async function handleRepairDoc(docId: string) {
    setError(null);
    setActionMsg(null);
    setReindexingId(docId);
    try {
      const res = await api.reindexDocument(docId);
      setActionMsg(`Re-indexed '${res.file_name}' (${res.chunks_indexed} chunks).`);
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to re-index document.");
    } finally {
      setReindexingId(null);
    }
  }

  async function handleRevokeUser(u: AdminUserSummary) {
    setError(null);
    setActionMsg(null);
    setRevokingId(u.id);
    try {
      const res = await api.revokeUserSessions(u.id);
      setActionMsg(
        `Revoked active sessions for ${u.email} (token_version=${res.token_version}).`,
      );
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to revoke sessions.");
    } finally {
      setRevokingId(null);
    }
  }

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <div className="container" style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h1 style={{ margin: 0, fontSize: "1.25rem" }}>System & Index Diagnostics</h1>
        <button type="button" className="btn" onClick={() => void refresh()} disabled={loading}>
          {loading ? "Refreshing..." : "Refresh"}
        </button>
      </div>

      {error && <div className="error-box">{error}</div>}
      {actionMsg && <div className="ok-box">{actionMsg}</div>}

      {info && (
        <>
          <div className="grid-cards">
            <div className="card">
              <div className="muted" style={{ fontSize: "0.82rem" }}>
                Runtime Status
              </div>
              <div style={{ marginTop: 8 }}>
                <span className={`pill ${info.degraded ? "pill-warn" : "pill-ok"}`}>
                  {info.status.toUpperCase()}
                </span>
              </div>
              {info.degraded_reason && (
                <p className="muted" style={{ fontSize: "0.82rem", marginBottom: 0 }}>
                  {info.degraded_reason}
                </p>
              )}
            </div>

            <div className="card">
              <div className="muted" style={{ fontSize: "0.82rem" }}>
                Index Parity (Qdrant vs Sparse)
              </div>
              <div style={{ marginTop: 8, fontSize: "1.15rem", fontWeight: 600 }}>
                {info.qdrant_points ?? "N/A"} vectors / {info.indexed_chunks} sparse
              </div>
              <div style={{ marginTop: 6 }}>
                <span className={`pill ${info.index_in_sync ? "pill-ok" : "pill-warn"}`}>
                  {info.index_in_sync ? "In Sync" : "Mismatch Detected"}
                </span>
              </div>
            </div>

            <div className="card">
              <div className="muted" style={{ fontSize: "0.82rem" }}>
                Retrieval Models
              </div>
              <div style={{ marginTop: 8, fontSize: "0.9rem" }}>
                <div>
                  <strong>Embedder:</strong> {info.embedding_model}
                </div>
                <div>
                  <strong>Reranker:</strong> {info.reranker_model} (
                  {info.enable_reranking ? "Enabled" : "Disabled"})
                </div>
                <div>
                  <strong>Provider:</strong> {info.execution_provider}
                </div>
              </div>
            </div>

            <div className="card">
              <div className="muted" style={{ fontSize: "0.82rem" }}>
                Generation LLM & Store
              </div>
              <div style={{ marginTop: 8, fontSize: "0.9rem" }}>
                <div>
                  <strong>LLM:</strong> {info.llm_provider} ({info.llm_model})
                </div>
                <div>
                  <strong>Vector Mode:</strong> {info.vector_store_mode}
                </div>
              </div>
            </div>
          </div>

          {metrics && (
            <div className="card">
              <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>Operational Metrics</h2>
              <div className="grid-cards">
                <div>
                  <div className="muted" style={{ fontSize: "0.8rem" }}>HTTP Requests</div>
                  <div style={{ fontSize: "1.1rem", fontWeight: 600 }}>
                    {metrics.http_requests_total} ({metrics.http_avg_duration_ms}ms avg)
                  </div>
                  <div className="muted" style={{ fontSize: "0.78rem" }}>
                    4xx: {metrics.http_errors_4xx_total} • 5xx: {metrics.http_errors_5xx_total}
                  </div>
                </div>
                <div>
                  <div className="muted" style={{ fontSize: "0.8rem" }}>RAG Queries & Gate</div>
                  <div style={{ fontSize: "1.1rem", fontWeight: 600 }}>
                    {metrics.rag_queries_total} total ({metrics.rag_overview_queries_total} overview)
                  </div>
                  <div className="muted" style={{ fontSize: "0.78rem" }}>
                    Evidence Gate refusals: {metrics.rag_evidence_rejections_total}
                  </div>
                </div>
                <div>
                  <div className="muted" style={{ fontSize: "0.8rem" }}>Retrieval Cache</div>
                  <div style={{ fontSize: "1.1rem", fontWeight: 600 }}>
                    {(metrics.rag_cache_hit_rate * 100).toFixed(1)}% hit rate
                  </div>
                  <div className="muted" style={{ fontSize: "0.78rem" }}>
                    Hits: {metrics.rag_cache_hits_total} • Misses: {metrics.rag_cache_misses_total}
                  </div>
                </div>
                <div>
                  <div className="muted" style={{ fontSize: "0.8rem" }}>Ingestion & Auth</div>
                  <div style={{ fontSize: "1.1rem", fontWeight: 600 }}>
                    {metrics.ingest_commits_total} commits / {metrics.ingest_failures_total} failed
                  </div>
                  <div className="muted" style={{ fontSize: "0.78rem" }}>
                    Logins: {metrics.auth_logins_success_total} ok / {metrics.auth_logins_failed_total} failed
                  </div>
                </div>
              </div>
            </div>
          )}

          {info.mismatched_docs.length > 0 && (
            <div className="card">
              <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>Mismatched Documents</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Document ID</th>
                      <th>Qdrant Chunks</th>
                      <th>Sparse Chunks</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {info.mismatched_docs.map((m) => (
                      <tr key={m.doc_id}>
                        <td>
                          <code>{m.doc_id}</code>
                        </td>
                        <td>{m.qdrant_chunks}</td>
                        <td>{m.bm25_chunks}</td>
                        <td>
                          <button
                            type="button"
                            className="btn"
                            style={{ padding: "4px 10px", fontSize: "0.78rem" }}
                            disabled={reindexingId === m.doc_id}
                            onClick={() => void handleRepairDoc(m.doc_id)}
                          >
                            {reindexingId === m.doc_id ? "Repairing..." : "Re-index"}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {currentUser.role === "admin" && users.length > 0 && (
            <div className="card">
              <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>
                User Sessions ({users.length})
              </h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Email</th>
                      <th>Role</th>
                      <th>Token Version</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {users.map((u) => (
                      <tr key={u.id}>
                        <td>{u.email}</td>
                        <td>
                          <span className={`pill ${u.role === "admin" ? "pill-accent" : ""}`}>
                            {u.role}
                          </span>
                        </td>
                        <td>v{u.token_version}</td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-danger"
                            style={{ padding: "4px 10px", fontSize: "0.78rem" }}
                            disabled={revokingId === u.id}
                            onClick={() => void handleRevokeUser(u)}
                          >
                            {revokingId === u.id ? "Revoking..." : "Revoke Sessions"}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default function SystemPage() {
  return <AppShell>{(user) => <SystemDiagnostics currentUser={user} />}</AppShell>;
}
