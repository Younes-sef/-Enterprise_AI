"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { api, getStoredToken, setStoredToken } from "@/lib/api";
import type { ReadyStatus, UserProfile } from "@/lib/types";

interface AuthContextValue {
  user: UserProfile | null;
  readyStatus: ReadyStatus | null;
  readyError: string | null;
  loading: boolean;
  loginWithToken: (token: string, profile: UserProfile) => void;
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
    const token = getStoredToken();
    if (!token) {
      setUser(null);
      setLoading(false);
      return;
    }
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
      setStoredToken(null);
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);

  const loginWithToken = useCallback((token: string, profile: UserProfile) => {
    setStoredToken(token);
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
      // Clear local session even if server request fails
    } finally {
      setStoredToken(null);
      setUser(null);
    }
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      readyStatus,
      readyError,
      loading,
      loginWithToken,
      logout,
      refreshSession,
    }),
    [user, readyStatus, readyError, loading, loginWithToken, logout, refreshSession],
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
