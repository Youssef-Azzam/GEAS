import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';

export const SECRET_CODE = import.meta.env.VITE_DEMO_GRANT_CODE || '';
export const STORAGE_KEY = 'geas_auth_session';
const DEMO_GRANT_ENABLED = import.meta.env.DEV || import.meta.env.VITE_ALLOW_DEMO_GRANT === '1';

const LOCAL_TOKEN_PREFIX = 'local-dashboard-token';
const LOCAL_GUEST_TOKEN_PREFIX = 'local-dashboard-guest-token';
const PUBLIC_GUEST_TOKEN_PREFIX = 'public-dashboard-guest-token';
const DEFAULT_FINAL_TWIN_API_BASE_URL = 'http://127.0.0.1:5178';

function getFinalTwinApiBaseUrl() {
  const configured = import.meta.env.VITE_FINAL_TWIN_API_BASE_URL;
  if (configured) return String(configured).replace(/\/+$/, '');
  try {
    if (!['localhost', '127.0.0.1', '::1'].includes(window.location.hostname)) {
      return window.location.origin.replace(/\/+$/, '');
    }
  } catch {
    // Browser-only helper; keep local development default when window is absent.
  }
  return DEFAULT_FINAL_TWIN_API_BASE_URL;
}

function canUseLocalSession() {
  return import.meta.env.DEV || ['localhost', '127.0.0.1', '::1'].includes(window.location.hostname);
}

function createLocalSession(operatorId = 'OPERATOR_ADMIN', remember = false) {
  const normalizedOperator = operatorId?.trim() || 'OPERATOR_ADMIN';
  return {
    operatorId: normalizedOperator,
    displayName: normalizedOperator.replace(/[_-]+/g, ' '),
    role: 'admin',
    permissions: ['*'],
    authSource: 'local-dev',
    remember: Boolean(remember),
    token: `${LOCAL_TOKEN_PREFIX}-${Date.now()}`,
  };
}

export function createPublicGuestSession() {
  return {
    operatorId: 'GUEST_DEMO',
    displayName: 'Guest Viewer',
    role: 'guest',
    permissions: ['read:dashboard', 'read:grid', 'read:ev'],
    authSource: 'public-guest',
    remember: false,
    token: `${PUBLIC_GUEST_TOKEN_PREFIX}-${Date.now()}`,
  };
}

export function isBrowserGuestToken(token = '') {
  return token.startsWith(PUBLIC_GUEST_TOKEN_PREFIX) || token.startsWith(LOCAL_GUEST_TOKEN_PREFIX);
}

async function readJsonResponse(response) {
  const contentType = response.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new Error(`Expected JSON auth response, received ${contentType || 'unknown content type'}`);
  }
  return response.json();
}

function readSavedSession() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    return saved ? JSON.parse(saved) : null;
  } catch {
    return null;
  }
}

function stripGrantFromUrl() {
  try {
    const params = new URLSearchParams(window.location.search);
    const grant = params.get('grant');
    if (!grant) return null;
    params.delete('grant');
    const remainingQuery = params.toString();
    const cleanUrl = `${window.location.pathname}${remainingQuery ? `?${remainingQuery}` : ''}${window.location.hash || ''}`;
    window.history.replaceState({}, '', cleanUrl);
    return grant;
  } catch {
    return null;
  }
}

async function authApiFetch(path, init = {}) {
  return fetch(`${getFinalTwinApiBaseUrl()}${path}`, init);
}

const AuthContext = createContext(null);

export const AuthProvider = ({ children }) => {
  const [auth, setAuth] = useState(() => readSavedSession());
  const [authError, setAuthError] = useState('');

  const persistSession = useCallback((sessionWithToken) => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessionWithToken));
    setAuth(sessionWithToken);
  }, []);

  const login = useCallback(async (operatorId, key, remember = false) => {
    setAuthError('');
    const normalizedOperator = operatorId?.trim() || 'OPERATOR_ADMIN';
    const normalizedKey = key?.trim() || '';

    try {
      let response = await authApiFetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operatorId: normalizedOperator, key: normalizedKey, remember }),
      });
      if (!response.ok && response.status === 404) {
        response = await fetch(`${getFinalTwinApiBaseUrl()}/api/auth/login`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ operatorId: normalizedOperator, key: normalizedKey, remember }),
        });
      }
      if (!response.ok) {
        throw new Error(`Auth API returned ${response.status}`);
      }
      const payload = await readJsonResponse(response);
      const sessionWithToken = {
        ...(payload.session || {}),
        token: payload.token,
        remember: Boolean(remember),
      };
      persistSession(sessionWithToken);
      return true;
    } catch {
      if (canUseLocalSession() && normalizedKey) {
        persistSession(createLocalSession(normalizedOperator, remember));
        return true;
      }
      setAuthError(
        canUseLocalSession()
          ? 'Enter any local operator ID and key to open the development dashboard.'
          : 'Access could not be verified. Check the operator ID and key.',
      );
      return false;
    }
  }, [persistSession]);

  const loginAsGuest = useCallback(async () => {
    setAuthError('');
    persistSession(createPublicGuestSession());
    return true;
  }, [persistSession]);

  const logout = useCallback(async () => {
    try {
      await authApiFetch('/api/auth/logout', { method: 'POST' });
    } catch {
      // Local logout should still complete if the API is down.
    }
    localStorage.removeItem(STORAGE_KEY);
    setAuth(null);
  }, []);

  const hasPermission = useCallback((permission) => {
    if (!auth) return false;
    const permissions = new Set(auth.permissions || []);
    return permissions.has('*') || permissions.has(permission);
  }, [auth]);

  const refreshSession = useCallback(async () => {
    const token = auth?.token;
    if (!token) return null;
    if (isBrowserGuestToken(token)) {
      return auth;
    }
    if (token.startsWith(LOCAL_TOKEN_PREFIX) && canUseLocalSession()) {
      return auth;
    }
    const response = await authApiFetch('/api/auth/session', {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!response.ok) {
      localStorage.removeItem(STORAGE_KEY);
      setAuth(null);
      return null;
    }
    const payload = await response.json();
    const refreshed = { ...(payload.session || {}), token };
    persistSession(refreshed);
    return refreshed;
  }, [auth, persistSession]);

  useEffect(() => {
    const token = auth?.token;
    if (!token || token.startsWith(LOCAL_TOKEN_PREFIX) || isBrowserGuestToken(token)) return undefined;

    let cancelled = false;
    refreshSession().catch(() => {
      if (cancelled) return;
      localStorage.removeItem(STORAGE_KEY);
      setAuth(null);
    });
    return () => {
      cancelled = true;
    };
  }, [auth?.token, refreshSession]);

  useEffect(() => {
    const grant = stripGrantFromUrl();
    if (DEMO_GRANT_ENABLED && grant === SECRET_CODE && !auth) {
      login('OPERATOR_ADMIN', SECRET_CODE, true);
    }
  }, [auth, login]);

  return (
    <AuthContext.Provider value={{
      auth,
      authError,
      login,
      loginAsGuest,
      logout,
      refreshSession,
      hasPermission,
      isAuthenticated: !!auth?.token,
    }}>
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
};
