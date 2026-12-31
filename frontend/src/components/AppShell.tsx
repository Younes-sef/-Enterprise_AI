"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect } from "react";
import { useAuth } from "@/components/AuthProvider";
import type { UserProfile } from "@/lib/types";

interface AppShellProps {
  children: (user: UserProfile) => React.ReactNode;
}

export function AppShell({ children }: AppShellProps) {
  const pathname = usePathname();
  const router = useRouter();
  const { user, readyStatus, readyError, loading, logout } = useAuth();

  useEffect(() => {
    if (!loading && !user) {
      router.replace("/login");
    }
  }, [loading, user, router]);

  async function handleLogout() {
    await logout();
    router.replace("/login");
  }

  if (loading || !user) {
    return (
      <div className="auth-wrap">
        <div className="muted">Loading workspace...</div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <Link href="/" className="brand">
            <span className="brand-dot" />
            <span>ragFlow</span>
          </Link>
          <nav className="nav-links">
            <Link href="/" className={`nav-link ${pathname === "/" ? "active" : ""}`}>
              Chat
            </Link>
            <Link
              href="/documents"
              className={`nav-link ${pathname?.startsWith("/documents") ? "active" : ""}`}
            >
              Documents
            </Link>
            <Link
              href="/system"
              className={`nav-link ${pathname?.startsWith("/system") ? "active" : ""}`}
            >
              System
            </Link>
          </nav>
        </div>

        <div className="user-bar">
          {readyError ? (
            <span className="pill pill-danger">API Offline</span>
          ) : readyStatus?.status === "degraded" ? (
            <span className="pill pill-warn">Index Degraded</span>
          ) : (
            <span className="pill pill-ok">Ready</span>
          )}
          <span className="pill">
            {user.email} ({user.role})
          </span>
          <button type="button" className="btn" onClick={handleLogout}>
            Sign out
          </button>
        </div>
      </header>

      {readyStatus?.status === "degraded" && (
        <div className="banner-warn">
          <strong>Degraded index parity detected:</strong>{" "}
          {readyStatus.reason || "Re-ingest affected documents on the Documents page to restore parity."}
        </div>
      )}

      {children(user)}
    </div>
  );
}
