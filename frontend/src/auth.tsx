import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { api } from './api';
import type { Me } from './types';

interface AuthCtx {
  me: Me | null;
  loading: boolean;
  signIn: (login: string, password: string, totp: string) => Promise<void>;
  signOut: () => Promise<void>;
}
const Ctx = createContext<AuthCtx | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [me, setMe] = useState<Me | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.me().then(setMe).catch(() => setMe(null)).finally(() => setLoading(false));
    const h = () => setMe(null);
    window.addEventListener('rw-unauthorized', h);
    return () => window.removeEventListener('rw-unauthorized', h);
  }, []);

  const signIn = useCallback(async (l: string, p: string, t: string) => {
    await api.login(l, p, t);
    setMe(await api.me());
  }, []);
  const signOut = useCallback(async () => {
    try { await api.logout(); } finally { setMe(null); }
  }, []);
  const value = useMemo(() => ({ me, loading, signIn, signOut }), [me, loading, signIn, signOut]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useAuth(): AuthCtx {
  const c = useContext(Ctx);
  if (!c) throw new Error('AuthProvider missing');
  return c;
}
