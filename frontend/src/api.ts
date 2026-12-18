import { pl } from './i18n/pl';
import type * as T from './types';

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

function plMessage(status: number, detail?: unknown): string {
  // Komunikaty serwera są po polsku (kontrakt); w innym wypadku używamy własnych.
  if (typeof detail === 'string' && detail.trim() && /[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ ]/.test(detail)) return detail;
  return pl.errors[status] ?? pl.errors.generic;
}

async function raw(path: string, init: RequestInit = {}): Promise<Response> {
  let res: Response;
  try {
    res = await fetch('/api' + path, { credentials: 'same-origin', ...init });
  } catch {
    throw new ApiError(0, pl.errors.network);
  }
  if (!res.ok) {
    let detail: unknown;
    try { const j = await res.json(); detail = j.detail ?? j.message ?? j.error; } catch { /* brak treści */ }
    if (res.status === 401 && !path.startsWith('/auth/login')) window.dispatchEvent(new Event('rw-unauthorized'));
    throw new ApiError(res.status, plMessage(res.status, detail));
  }
  return res;
}

async function json<R>(path: string, init: RequestInit = {}): Promise<R> {
  const res = await raw(path, init);
  if (res.status === 204) return undefined as R;
  const text = await res.text();
  return (text ? JSON.parse(text) : undefined) as R;
}

const body = (method: string, data: unknown): RequestInit => ({
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
});
const list = <R,>(v: unknown, key: string): R[] =>
  Array.isArray(v) ? (v as R[]) : ((v as Record<string, R[]> | null)?.[key] ?? []);
const qs = (p: Record<string, string | number | undefined>) => {
  const s = new URLSearchParams();
  Object.entries(p).forEach(([k, v]) => { if (v !== undefined && v !== '') s.set(k, String(v)); });
  const r = s.toString();
  return r ? '?' + r : '';
};

export async function saveBlob(res: Response, fallbackName: string) {
  const blob = await res.blob();
  const cd = res.headers.get('Content-Disposition') ?? '';
  const m = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(cd);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = m ? decodeURIComponent(m[1]) : fallbackName;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const api = {
  login: (login: string, password: string, totp_code: string) =>
    json<void>('/auth/login', body('POST', { login, password, totp_code })),
  logout: () => json<void>('/auth/logout', { method: 'POST' }),
  me: () => json<T.Me>('/auth/me'),

  users: async () => list<T.User>(await json('/users'), 'users'),
  createUser: (d: { login: string; password: string; role: T.Role }) => json<T.CreatedUser>('/users', body('POST', d)),
  patchUser: (id: string, d: { role?: T.Role; unlock?: boolean }) => json<T.User>(`/users/${id}`, body('PATCH', d)),
  deleteUser: (id: string) => json<void>(`/users/${id}`, { method: 'DELETE' }),

  getRetention: () => json<{ default_retention_s: number }>('/settings/retention'),
  setRetention: (s: number) => json<void>('/settings/retention', body('PUT', { default_retention_s: s })),

  reporters: async () => list<T.Reporter>(await json('/reporters'), 'reporters'),
  createReporter: (fd: FormData) => json<T.Reporter>('/reporters', { method: 'POST', body: fd }),
  deleteReporter: (id: string) => json<void>(`/reporters/${id}`, { method: 'DELETE' }),

  tasks: async () => list<T.Task>(await json('/tasks'), 'tasks'),
  task: (id: string) => json<T.Task>(`/tasks/${id}`),
  createTask: (fd: FormData) => json<T.Task>('/tasks', { method: 'POST', body: fd }),
  deleteTask: (id: string) => json<void>(`/tasks/${id}`, { method: 'DELETE' }),
  review: (id: string) => json<T.Review>(`/tasks/${id}/review`),
  corrections: (id: string, c: T.Corrections) => json<unknown>(`/tasks/${id}/corrections`, body('POST', c)),
  approve: (id: string) => json<unknown>(`/tasks/${id}/approve`, { method: 'POST' }),
  newVersion: (id: string) => json<T.Task>(`/tasks/${id}/new-version`, { method: 'POST' }),
  result: (id: string) => raw(`/tasks/${id}/result`),
  previewUrl: (id: string) => `/api/tasks/${id}/preview`,

  live: async () => list<T.LiveSession>(await json('/live'), 'sessions'),
  liveStart: (d: { source_url: string; scope_face: boolean; scope_txt: boolean; scope_voice: boolean; reporter_id?: string | null; retention_s?: number | null }) =>
    json<T.LiveSession>('/live/start', body('POST', d)),
  liveStop: (id: string) => json<unknown>(`/live/${id}/stop`, { method: 'POST' }),
  liveStatus: (id: string) => json<T.LiveStatus>(`/live/${id}/status`),

  restoreTasks: async () => list<T.RestoreTask>(await json('/restore/tasks'), 'tasks'),
  restore: (id: string, key_password: string, totp_code: string) =>
    raw(`/restore/${id}`, body('POST', { key_password, totp_code })),

  audit: async (p: Record<string, string | number | undefined>) => {
    const r = await json<unknown>('/audit' + qs(p));
    const items = list<T.AuditEvent>(r, 'items');
    const total = (r as { total?: number } | null)?.total ?? items.length;
    return { items, total };
  },
  taskStats: (id: string) => json<T.TaskStats>(`/stats/tasks/${id}`),
  globalStats: (p: { from_ts?: number; to_ts?: number }) => json<Record<string, number>>('/stats/global' + qs(p)),
  exportCsv: (p: { from_ts?: number; to_ts?: number }) => raw('/stats/global/export.csv' + qs(p)),
};
