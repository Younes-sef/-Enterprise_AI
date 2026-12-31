"use client";

import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ApiError, api } from "@/lib/api";
import type { SystemInfoResponse } from "@/lib/types";

function SystemDiagnostics() {
  const [info, setInfo] = useState<SystemInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.info();
      setInfo(data);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load system diagnostics.");
    } finally {
      setLoading(false);
    }
  }, []);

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
                Index Parity (Qdrant vs BM25)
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

          {info.mismatched_docs.length > 0 && (
            <div className="card">
              <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>Mismatched Documents</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Document ID</th>
                      <th>Qdrant Chunks</th>
                      <th>BM25 Chunks</th>
                    </tr>
                  </thead>
                  <tbody>
                    {info.mismatched_docs.map((m) => (
                      <tr key={m.doc_id}>
                        <td>{m.doc_id}</td>
                        <td>{m.qdrant_chunks}</td>
                        <td>{m.bm25_chunks}</td>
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
  return <AppShell>{() => <SystemDiagnostics />}</AppShell>;
}
