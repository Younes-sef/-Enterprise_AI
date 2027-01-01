"use client";

import { DragEvent, FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ApiError, api } from "@/lib/api";
import type {
  DocVisibility,
  DocumentSummary,
  IngestionJobSummary,
  UserProfile,
} from "@/lib/types";

const ALLOWED_EXTS = [".pdf", ".docx", ".md", ".txt"];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function isSupportedFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  return ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
}

function jobStatusPillClass(status: IngestionJobSummary["status"]): string {
  if (status === "ready") return "pill-ok";
  if (status === "failed") return "pill-danger";
  if (status === "processing") return "pill-accent";
  return "pill-warn";
}

function DocumentsConsole({ currentUser }: { currentUser: UserProfile }) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [jobs, setJobs] = useState<IngestionJobSummary[]>([]);
  const [filterVis, setFilterVis] = useState<"all" | DocVisibility>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [queuedFiles, setQueuedFiles] = useState<File[]>([]);
  const [uploadVis, setUploadVis] = useState<DocVisibility>("private");
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(true);
  const [verifyingParity, setVerifyingParity] = useState(false);
  const [submittingUpload, setSubmittingUpload] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [reindexingId, setReindexingId] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [inspectedDoc, setInspectedDoc] = useState<DocumentSummary | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const prevActiveJobIdsRef = useRef<Set<string>>(new Set());

  const loadDocs = useCallback(
    async (verifyParity = false) => {
      if (verifyParity) {
        setVerifyingParity(true);
      } else {
        setLoading(true);
      }
      try {
        const res = await api.listDocuments(
          filterVis === "all" ? undefined : filterVis,
          verifyParity,
        );
        setDocs(res.documents);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to load documents.");
      } finally {
        setLoading(false);
        setVerifyingParity(false);
      }
    },
    [filterVis],
  );

  const loadJobs = useCallback(async () => {
    try {
      const res = await api.listJobs(30);
      const nextJobs = res.jobs;
      const prevActive = prevActiveJobIdsRef.current;
      const finishedReady = nextJobs.some(
        (j) => prevActive.has(j.job_id) && j.status === "ready",
      );
      prevActiveJobIdsRef.current = new Set(
        nextJobs
          .filter((j) => j.status === "queued" || j.status === "processing")
          .map((j) => j.job_id),
      );
      setJobs(nextJobs);
      if (finishedReady) {
        await loadDocs(false);
      }
    } catch {
      // Background job refresh errors stay non-fatal
    }
  }, [loadDocs]);

  useEffect(() => {
    void loadDocs(false);
    void loadJobs();
  }, [loadDocs, loadJobs]);

  const activeJobs = useMemo(
    () => jobs.filter((j) => j.status === "queued" || j.status === "processing"),
    [jobs],
  );

  useEffect(() => {
    if (activeJobs.length === 0) return;
    const timer = window.setInterval(() => {
      void loadJobs();
    }, 1200);
    return () => {
      window.clearInterval(timer);
    };
  }, [activeJobs.length, loadJobs]);

  const visibleDocs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return docs;
    return docs.filter(
      (d) =>
        d.file_name.toLowerCase().includes(q) ||
        (d.owner_email ?? "").toLowerCase().includes(q) ||
        d.doc_id.toLowerCase().includes(q),
    );
  }, [docs, searchQuery]);

  function addFilesToQueue(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    const incoming = Array.from(fileList);
    const invalid = incoming.filter((f) => !isSupportedFile(f));
    const valid = incoming.filter(isSupportedFile);

    if (invalid.length > 0) {
      setError(
        `Unsupported extension for: ${invalid.map((f) => f.name).join(", ")}. Allowed: ${ALLOWED_EXTS.join(", ")}`,
      );
    }
    if (valid.length > 0) {
      setQueuedFiles((prev) => {
        const existingNames = new Set(prev.map((f) => `${f.name}:${f.size}`));
        return [...prev, ...valid.filter((f) => !existingNames.has(`${f.name}:${f.size}`))];
      });
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    addFilesToQueue(e.dataTransfer.files);
  }

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (queuedFiles.length === 0 || submittingUpload) return;

    setError(null);
    setStatusMsg(null);
    setSubmittingUpload(true);
    const submitted: IngestionJobSummary[] = [];

    try {
      for (let i = 0; i < queuedFiles.length; i += 1) {
        const file = queuedFiles[i];
        setUploadProgress(`Queueing ${i + 1} / ${queuedFiles.length}: ${file.name}`);
        const job = await api.ingestDocumentAsync(file, uploadVis);
        submitted.push(job);
      }

      prevActiveJobIdsRef.current = new Set([
        ...prevActiveJobIdsRef.current,
        ...submitted.map((j) => j.job_id),
      ]);
      setJobs((prev) => {
        const byId = new Map(prev.map((j) => [j.job_id, j]));
        for (const j of submitted) byId.set(j.job_id, j);
        return Array.from(byId.values()).sort(
          (a, b) => new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime(),
        );
      });
      setStatusMsg(
        `Queued ${submitted.length} background ingestion job(s). Live status updates below.`,
      );
      setQueuedFiles([]);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      await loadJobs();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Upload failed.");
    } finally {
      setSubmittingUpload(false);
      setUploadProgress(null);
    }
  }

  async function handleInspect(doc: DocumentSummary) {
    setError(null);
    try {
      const detail = await api.getDocument(doc.doc_id);
      setInspectedDoc(detail);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load document details.");
    }
  }

  async function handleDownload(doc: DocumentSummary) {
    setError(null);
    setDownloadingId(doc.doc_id);
    try {
      await api.downloadDocument(doc.doc_id, doc.file_name);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Download failed.");
    } finally {
      setDownloadingId(null);
    }
  }

  async function handleReindex(doc: DocumentSummary) {
    setError(null);
    setStatusMsg(null);
    setReindexingId(doc.doc_id);
    try {
      const res = await api.reindexDocument(doc.doc_id);
      setStatusMsg(`Re-indexed '${res.file_name}' (${res.chunks_indexed} chunks).`);
      await loadDocs(true);
      if (inspectedDoc?.doc_id === doc.doc_id) {
        const refreshed = await api.getDocument(doc.doc_id);
        setInspectedDoc(refreshed);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Re-index failed.");
    } finally {
      setReindexingId(null);
    }
  }

  async function handleDelete(doc: DocumentSummary) {
    setError(null);
    setStatusMsg(null);
    setDeletingId(doc.doc_id);
    setConfirmDeleteId(null);
    try {
      await api.deleteDocument(doc.doc_id);
      if (inspectedDoc?.doc_id === doc.doc_id) {
        setInspectedDoc(null);
      }
      setStatusMsg(`Deleted '${doc.file_name}' from Qdrant, sparse index, storage, and catalog.`);
      await loadDocs(false);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Delete failed.");
    } finally {
      setDeletingId(null);
    }
  }

  const recentJobs = jobs.slice(0, 8);
  const doneCount = recentJobs.filter((j) => j.status === "ready" || j.status === "failed").length;
  const batchProgressPct =
    activeJobs.length === 0
      ? 100
      : Math.max(8, Math.round((doneCount / Math.max(1, recentJobs.length)) * 100));

  return (
    <div className="container" style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div className="card">
        <h1 style={{ marginTop: 0, marginBottom: 8, fontSize: "1.25rem" }}>Ingest Documents</h1>
        <p className="muted" style={{ marginTop: 0, fontSize: "0.9rem" }}>
          Drag and drop or select <code>.pdf</code>, <code>.docx</code>, <code>.md</code>, or{" "}
          <code>.txt</code> files. Uploads run asynchronously in background jobs while source files
          remain retained for download and re-indexing.
        </p>

        {error && (
          <div className="error-box" style={{ marginBottom: 12 }}>
            {error}
          </div>
        )}
        {statusMsg && (
          <div className="ok-box" style={{ marginBottom: 12 }}>
            {statusMsg}
          </div>
        )}

        <form onSubmit={handleUpload} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept={ALLOWED_EXTS.join(",")}
              style={{ display: "none" }}
              onChange={(e) => addFilesToQueue(e.target.files)}
            />
            <div style={{ fontWeight: 500 }}>
              {dragging
                ? "Drop files here to queue for ingestion"
                : "Click to choose files or drag & drop here"}
            </div>
            <div className="muted" style={{ fontSize: "0.82rem", marginTop: 4 }}>
              Supports multiple documents in one batch ({ALLOWED_EXTS.join(", ")})
            </div>
          </div>

          {queuedFiles.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              {queuedFiles.map((f, idx) => (
                <span key={`${f.name}-${f.size}-${idx}`} className="pill">
                  {f.name} ({formatBytes(f.size)})
                  <button
                    type="button"
                    onClick={() =>
                      setQueuedFiles((prev) => prev.filter((_, itemIdx) => itemIdx !== idx))
                    }
                    style={{
                      background: "none",
                      border: "none",
                      cursor: "pointer",
                      padding: 0,
                      marginLeft: 4,
                      color: "#fca5a5",
                    }}
                    aria-label={`Remove ${f.name}`}
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}

          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 }}>
            <select
              className="input"
              style={{ width: "auto" }}
              value={uploadVis}
              onChange={(e) => setUploadVis(e.target.value as DocVisibility)}
            >
              <option value="private">Private (Only Me)</option>
              <option value="shared">Shared (All Workspace Users)</option>
            </select>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={queuedFiles.length === 0 || submittingUpload}
            >
              {submittingUpload
                ? uploadProgress || "Queueing..."
                : `Upload & Index${queuedFiles.length > 1 ? ` (${queuedFiles.length})` : ""}`}
            </button>
          </div>
        </form>
      </div>

      {recentJobs.length > 0 && (
        <div className="card">
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
              marginBottom: 10,
            }}
          >
            <div>
              <h2 style={{ margin: 0, fontSize: "1.05rem" }}>
                Ingestion Jobs{" "}
                {activeJobs.length > 0 ? `(${activeJobs.length} active)` : `(Recent ${recentJobs.length})`}
              </h2>
            </div>
            <button type="button" className="btn" onClick={() => void loadJobs()}>
              Refresh Jobs
            </button>
          </div>

          {activeJobs.length > 0 && (
            <div style={{ marginBottom: 12 }}>
              <div className="progress-track" aria-label="Ingestion progress">
                <div
                  className="progress-fill indeterminate"
                  style={{ width: `${batchProgressPct}%` }}
                />
              </div>
              <div className="muted" style={{ fontSize: "0.78rem", marginTop: 4 }}>
                Processing background queue ({doneCount}/{recentJobs.length} completed)...
              </div>
            </div>
          )}

          <div className="jobs-list">
            {recentJobs.map((job) => (
              <div key={job.job_id} className="job-row">
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div style={{ fontWeight: 500, fontSize: "0.9rem" }}>{job.file_name}</div>
                  {job.error_message ? (
                    <div style={{ color: "#fca5a5", fontSize: "0.8rem", marginTop: 2 }}>
                      {job.error_message}
                    </div>
                  ) : (
                    <div className="muted" style={{ fontSize: "0.76rem" }}>
                      {job.visibility} •{" "}
                      {job.status === "ready"
                        ? job.skipped_unchanged
                          ? `Unchanged (${job.chunks_indexed} chunks)`
                          : `Indexed ${job.chunks_indexed} chunks`
                        : job.status === "processing"
                          ? "Parsing, chunking, and indexing..."
                          : "Waiting in worker queue..."}
                    </div>
                  )}
                </div>
                <span className={`pill ${jobStatusPillClass(job.status)}`}>
                  {job.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {inspectedDoc && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 style={{ margin: 0, fontSize: "1.05rem" }}>
              Document Metadata: {inspectedDoc.file_name}
            </h2>
            <button type="button" className="btn" onClick={() => setInspectedDoc(null)}>
              Close
            </button>
          </div>
          <div
            className="muted"
            style={{
              marginTop: 10,
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
              gap: 8,
              fontSize: "0.84rem",
            }}
          >
            <div>
              <strong>Doc ID:</strong> <code>{inspectedDoc.doc_id}</code>
            </div>
            <div>
              <strong>SHA-256:</strong> <code>{inspectedDoc.checksum.slice(0, 16)}…</code>
            </div>
            <div>
              <strong>Visibility:</strong> {inspectedDoc.visibility}
            </div>
            <div>
              <strong>Status:</strong> {inspectedDoc.status} (
              {inspectedDoc.in_sync ? "Qdrant & sparse in sync" : "Mismatch"})
            </div>
            <div>
              <strong>Source Retained:</strong>{" "}
              {inspectedDoc.has_source_file ? "Yes (download & re-index ready)" : "No"}
            </div>
            <div>
              <strong>Chunks:</strong> {inspectedDoc.chunk_count} •{" "}
              {formatBytes(inspectedDoc.file_size_bytes)}
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            marginBottom: 14,
            flexWrap: "wrap",
            gap: 10,
          }}
        >
          <h2 style={{ margin: 0, fontSize: "1.1rem" }}>
            Indexed Knowledge Base ({visibleDocs.length})
          </h2>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="search"
              className="input"
              style={{ width: 210, padding: "6px 10px", fontSize: "0.85rem" }}
              placeholder="Filter by file or owner..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <button
              type="button"
              className="btn"
              onClick={() => void loadDocs(true)}
              disabled={verifyingParity}
              title="Run full Qdrant vs sparse count verification across documents"
            >
              {verifyingParity ? "Checking..." : "Verify Parity"}
            </button>
            {(["all", "shared", "private"] as const).map((vis) => (
              <button
                key={vis}
                type="button"
                className={`btn ${filterVis === vis ? "btn-primary" : ""}`}
                onClick={() => setFilterVis(vis)}
              >
                {vis === "all" ? "All" : vis === "shared" ? "Shared" : "My Private"}
              </button>
            ))}
          </div>
        </div>

        {loading ? (
          <div className="muted">Loading documents...</div>
        ) : visibleDocs.length === 0 ? (
          <div className="muted">No documents match this filter yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>File</th>
                  <th>Visibility</th>
                  <th>Owner</th>
                  <th>Chunks</th>
                  <th>Size</th>
                  <th>Sync</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {visibleDocs.map((doc) => {
                  const canModify =
                    doc.owner_id === currentUser.id || currentUser.role === "admin";
                  const isConfirming = confirmDeleteId === doc.doc_id;
                  return (
                    <tr key={doc.doc_id}>
                      <td>
                        <div style={{ fontWeight: 500 }}>{doc.file_name}</div>
                        <div className="muted" style={{ fontSize: "0.75rem" }}>
                          {doc.doc_id.slice(0, 12)}…
                        </div>
                      </td>
                      <td>
                        <span
                          className={`pill ${doc.visibility === "shared" ? "pill-accent" : ""}`}
                        >
                          {doc.visibility}
                        </span>
                      </td>
                      <td className="muted">{doc.owner_email || doc.owner_id?.slice(0, 8)}</td>
                      <td>{doc.chunk_count}</td>
                      <td className="muted">{formatBytes(doc.file_size_bytes)}</td>
                      <td>
                        {doc.in_sync ? (
                          <span className="pill pill-ok">In Sync</span>
                        ) : (
                          <span className="pill pill-warn">Out of Sync</span>
                        )}
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          <button
                            type="button"
                            className="btn"
                            style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                            onClick={() => void handleInspect(doc)}
                          >
                            Details
                          </button>
                          <button
                            type="button"
                            className="btn"
                            style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                            disabled={!doc.has_source_file || downloadingId === doc.doc_id}
                            title={
                              doc.has_source_file
                                ? "Download retained source file"
                                : "Source file was not retained on disk"
                            }
                            onClick={() => void handleDownload(doc)}
                          >
                            {downloadingId === doc.doc_id ? "Downloading..." : "Download"}
                          </button>
                          <button
                            type="button"
                            className="btn"
                            style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                            disabled={
                              !canModify || !doc.has_source_file || reindexingId === doc.doc_id
                            }
                            title={
                              !doc.has_source_file
                                ? "Source file not retained on disk"
                                : !canModify
                                  ? "Only the owner or an admin can re-index this document"
                                  : "Re-index document from stored source file"
                            }
                            onClick={() => void handleReindex(doc)}
                          >
                            {reindexingId === doc.doc_id ? "Re-indexing..." : "Re-index"}
                          </button>
                          {isConfirming ? (
                            <>
                              <button
                                type="button"
                                className="btn btn-danger"
                                style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                                disabled={deletingId === doc.doc_id}
                                onClick={() => void handleDelete(doc)}
                              >
                                Confirm
                              </button>
                              <button
                                type="button"
                                className="btn"
                                style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                                onClick={() => setConfirmDeleteId(null)}
                              >
                                Cancel
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-danger"
                              style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                              disabled={!canModify || deletingId === doc.doc_id}
                              title={
                                canModify
                                  ? "Delete document from all indexes"
                                  : "Only the owner or an admin can delete shared docs"
                              }
                              onClick={() => setConfirmDeleteId(doc.doc_id)}
                            >
                              {deletingId === doc.doc_id ? "Deleting..." : "Delete"}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

export default function DocumentsPage() {
  return <AppShell>{(user) => <DocumentsConsole currentUser={user} />}</AppShell>;
}
