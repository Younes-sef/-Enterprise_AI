"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { api } from "@/lib/api";
import type { ReadyStatus, UserProfile } from "@/lib/types";

interface AuthContextValue {
  user: UserProfile | null;
  readyStatus: ReadyStatus | null;
  readyError: string | null;
  loading: boolean;
  setSessionUser: (profile: UserProfile) => void;
  logout: () => Promise<void>;
  refreshSession: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [readyStatus, setReadyStatus] = useState<ReadyStatus | null>(null);
  const [readyError, setReadyError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refreshSession = useCallback(async () => {
    try {
      const [profile, ready] = await Promise.all([
        api.me(),
        api.ready().catch(() => null),
      ]);
      setUser(profile);
      if (ready) {
        setReadyStatus(ready);
        setReadyError(null);
      } else {
        setReadyError("Backend readiness probe failed.");
      }
    } catch {
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);

  const setSessionUser = useCallback((profile: UserProfile) => {
    setUser(profile);
    setLoading(false);
    void api
      .ready()
      .then((ready) => {
        setReadyStatus(ready);
        setReadyError(null);
      })
      .catch(() => {
        setReadyError("Backend readiness probe failed.");
      });
  }, []);

  const logout = useCallback(async () => {
    try {
      await api.logout();
    } catch {
      // Clear local session state even if server request fails
    } finally {
      setUser(null);
    }
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      readyStatus,
      readyError,
      loading,
      setSessionUser,
      logout,
      refreshSession,
    }),
    [user, readyStatus, readyError, loading, setSessionUser, logout, refreshSession],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider.");
  }
  return ctx;
}
