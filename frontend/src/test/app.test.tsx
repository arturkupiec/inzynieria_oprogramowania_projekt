import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { MemoryRouter } from 'react-router-dom';
import { App } from '../App';
import { AuthProvider } from '../auth';
import { pl } from '../i18n/pl';
import type { Role } from '../types';

type Handler = (url: string, init?: RequestInit) => { status?: number; body?: unknown; headers?: Record<string, string> } | undefined;

function mockApi(me: { id: string; login: string; role: Role } | null, extra?: Handler) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const custom = extra?.(url, init);
    if (custom) {
      return new Response(custom.body === undefined ? null : typeof custom.body === 'string' ? custom.body : JSON.stringify(custom.body),
        { status: custom.status ?? 200, headers: { 'Content-Type': 'application/json', ...(custom.headers ?? {}) } });
    }
    if (url === '/api/auth/me') {
      return me ? new Response(JSON.stringify(me), { status: 200 }) : new Response('{"detail":"Brak sesji"}', { status: 401 });
    }
    if (url === '/api/tasks') {
      return new Response(JSON.stringify([
        { id: 't1', original_filename: 'reportaz.mp4', media_format: 'mp4', scope_face: true, scope_txt: true, scope_voice: true,
          reporter_id: null, status: 'review', progress_pct: 100, original_deleted: false, created_at: 1700000000 },
        { id: 't2', original_filename: 'stary.mp4', media_format: 'mp4', scope_face: true, scope_txt: false, scope_voice: true,
          reporter_id: null, status: 'approved', progress_pct: 100, original_deleted: true, created_at: 1700000100 },
      ]), { status: 200 });
    }
    if (url === '/api/reporters') {
      return new Response(JSON.stringify([{ id: 'r1', name: 'Jan Kowalski', photo_count: 4, voice_duration_s: 35, consent_at: 1700000000 }]), { status: 200 });
    }
    if (url === '/api/tasks/t1/review') {
      return new Response(JSON.stringify({
        task: { id: 't1', original_filename: 'reportaz.mp4', media_format: 'mp4', width: 1280, height: 720, fps: 25,
          scope_face: true, scope_txt: true, scope_voice: true, reporter_id: null, status: 'review', progress_pct: 100, original_deleted: false, created_at: 1700000000 },
        tracks: [
          { id: 'tr1', category: 'face', pseudonym: 'Osoba 1', is_reporter: false, boxes: [[0, 10, 20, 80, 80]], source: 'auto', enabled: true },
          { id: 'tr2', category: 'face', pseudonym: 'Reporter', is_reporter: true, boxes: [[0, 200, 20, 80, 80]], source: 'auto', enabled: false },
        ],
        speech_segments: [
          { id: 's1', speaker: 'Osoba 1', start_ms: 500, end_ms: 2000, text: 'Nazywam się Anna Nowak', pii_type: 'person_name', action: 'beep' },
        ],
      }), { status: 200 });
    }
    if (url === '/api/live') return new Response(JSON.stringify([{ task_id: 'l1', output_rtsp_url: 'rtsp://localhost:8554/anon/l1', status: 'running' }]), { status: 200 });
    if (url === '/api/live/l1/status') return new Response(JSON.stringify({ latency_ms: 420, fps: 25, failsafe_active: true, buffer_fill_s: 1.5 }), { status: 200 });
    if (url === '/api/users') return new Response(JSON.stringify([{ id: 'u1', login: 'admin', role: 'admin' }, { id: 'u2', login: 'red1', role: 'editor', locked_until: Math.floor(Date.now() / 1000) + 600 }]), { status: 200 });
    if (url === '/api/settings/retention') return new Response(JSON.stringify({ default_retention_s: 86400 }), { status: 200 });
    if (url === '/api/restore/tasks') return new Response(JSON.stringify([{ task_id: 't1', original_filename: 'reportaz.mp4', delete_at: 1900000000 }]), { status: 200 });
    if (url.startsWith('/api/audit')) return new Response(JSON.stringify({ items: [{ id: 'a1', user_id: 'u1', user_login: 'admin', action: 'login_success', task_id: null, timestamp: 1700000000, ip: '127.0.0.1', details: { ok: true } }], total: 1 }), { status: 200 });
    if (url.startsWith('/api/stats/tasks/')) return new Response(JSON.stringify({ task_id: 't1', faces: 3, plates: 1, texts: 2, words_removed: 4, frames: 500, fps: 25, rtf: 0.5, bytes_in: 1024, duration_s: 20 }), { status: 200 });
    if (url.startsWith('/api/stats/global')) return new Response(JSON.stringify({ tasks_count: 2, total_faces: 5, avg_fps: 25 }), { status: 200 });
    return new Response('{}', { status: 200 });
  });
  vi.stubGlobal('fetch', fn);
  return fn;
}

function mount(route: string) {
  document.documentElement.lang = 'pl';
  return render(<MemoryRouter initialEntries={[route]}><AuthProvider><App /></AuthProvider></MemoryRouter>);
}

beforeEach(() => { vi.restoreAllMocks(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe('WCAG 2.1 AA (axe-core) i język polski na wszystkich widokach', () => {
  const cases: [string, { id: string; login: string; role: Role } | null, string][] = [
    ['/login', null, pl.login.title],
    ['/tasks', { id: 'e1', login: 'redaktor', role: 'editor' }, pl.tasks.title],
    ['/tasks/t1/review', { id: 'e1', login: 'redaktor', role: 'editor' }, pl.review.title],
    ['/live', { id: 'e1', login: 'redaktor', role: 'editor' }, pl.live.title],
    ['/stats', { id: 'e1', login: 'redaktor', role: 'editor' }, pl.stats.title],
    ['/reporters', { id: 'a1', login: 'admin', role: 'admin' }, pl.reporters.title],
    ['/admin', { id: 'a1', login: 'admin', role: 'admin' }, pl.admin.title],
    ['/restore', { id: 'r1', login: 'odtw', role: 'restorer' }, pl.restore.title],
    ['/audit', { id: 'r1', login: 'odtw', role: 'restorer' }, pl.audit.title],
  ];

  it.each(cases)('widok %s ma 0 naruszeń axe-core i poprawne landmarki', async (route, me, heading) => {
    mockApi(me);
    const { container } = mount(route);
    await screen.findByRole('heading', { level: 1, name: (n) => n.startsWith(heading) });
    expect(screen.getByRole('link', { name: pl.skipLink })).toHaveAttribute('href', '#main');
    expect(container.querySelector('main#main')).toBeInTheDocument();
    const results = await axe(container);
    expect(results).toHaveNoViolations();
  });
});

describe('Logowanie i blokada konta', () => {
  it('waliduje 6-cyfrowy TOTP i obsługuje kod 423 (blokada 15 min)', async () => {
    const user = userEvent.setup();
    mockApi(null, (url) => (url === '/api/auth/login' ? { status: 423, body: { detail: pl.login.locked } } : undefined));
    mount('/login');
    await screen.findByRole('heading', { name: pl.login.title });
    await user.type(screen.getByLabelText(pl.login.login), 'jan');
    await user.type(screen.getByLabelText(pl.login.password), 'haslo1234');
    await user.type(screen.getByLabelText(pl.login.totp), '12');
    await user.click(screen.getByRole('button', { name: pl.login.submit }));
    expect(await screen.findByText(pl.login.totpInvalid)).toBeInTheDocument();

    await user.clear(screen.getByLabelText(pl.login.totp));
    await user.type(screen.getByLabelText(pl.login.totp), '123456');
    await user.click(screen.getByRole('button', { name: pl.login.submit }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/15 minut/);
  });
});

describe('TasksPage – WF-08/T-04 (.mp3) i oznaczenie usunięcia oryginału', () => {
  it('dla pliku .mp3 automatycznie odznacza i wyłącza FACE oraz TXT, pokazuje „Oryginał usunięty”', async () => {
    mockApi({ id: 'e1', login: 'redaktor', role: 'editor' });
    mount('/tasks');
    await screen.findByText('stary.mp4');
    expect(screen.getByText(pl.tasks.originalDeleted)).toBeInTheDocument();

    const faceCb = screen.getByRole('checkbox', { name: pl.tasks.face });
    const txtCb = screen.getByRole('checkbox', { name: pl.tasks.txt });
    const voiceCb = screen.getByRole('checkbox', { name: pl.tasks.voice });
    expect(faceCb).toBeChecked();
    expect(txtCb).toBeChecked();

    const fileInput = document.getElementById('file-input') as HTMLInputElement;
    const mp3 = new File(['audio'], 'wywiad.mp3', { type: 'audio/mpeg' });
    fireEvent.change(fileInput, { target: { files: [mp3] } });

    await waitFor(() => {
      expect(faceCb).not.toBeChecked();
      expect(faceCb).toBeDisabled();
      expect(txtCb).not.toBeChecked();
      expect(txtCb).toBeDisabled();
      expect(voiceCb).toBeChecked();
    });
  });
});

describe('ReviewPage – WF-23 i dostępna korekta klawiaturowa', () => {
  it('blokuje „Pobierz plik wynikowy” przed zatwierdzeniem, pozwala dodać maskę formularzem i zatwierdzić', async () => {
    const user = userEvent.setup();
    let approved = false;
    const fetchMock = mockApi({ id: 'e1', login: 'redaktor', role: 'editor' }, (url, init) => {
      if (url === '/api/tasks/t1/corrections' && init?.method === 'POST') return { status: 200, body: {} };
      if (url === '/api/tasks/t1/approve' && init?.method === 'POST') {
        approved = true;
        return { status: 202, body: { id: 't1', original_filename: 'reportaz.mp4', media_format: 'mp4', scope_face: true, scope_txt: true, scope_voice: true, reporter_id: null, status: 'approved', progress_pct: 100, original_deleted: false, created_at: 1700000000 } };
      }
      if (url === '/api/tasks/t1' && approved) {
        return { status: 200, body: { id: 't1', original_filename: 'reportaz.mp4', media_format: 'mp4', scope_face: true, scope_txt: true, scope_voice: true, reporter_id: null, status: 'approved', progress_pct: 100, original_deleted: false, created_at: 1700000000 } };
      }
      return undefined;
    });
    mount('/tasks/t1/review');
    await screen.findByText(/Osoba 1 \(0–0\)/);
    expect(screen.getByText(/Anna Nowak/)).toBeInTheDocument();

    const dlBtn = screen.getByRole('button', { name: pl.review.download });
    expect(dlBtn).toBeDisabled();

    // Przełączenie keep/beep i dodanie ręcznej maski z klawiatury
    await user.click(screen.getByRole('button', { name: pl.review.beep }));
    await user.click(screen.getByRole('button', { name: pl.review.addMask }));
    await user.click(screen.getByRole('button', { name: pl.review.approve }));

    await waitFor(() => expect(dlBtn).not.toBeDisabled());
    expect(fetchMock).toHaveBeenCalledWith('/api/tasks/t1/corrections', expect.objectContaining({ method: 'POST' }));
    expect(screen.getByRole('button', { name: pl.review.newVersion })).toBeInTheDocument();

    // Domyślnie canvas nie blokuje kontrolek wideo (klasa .drawing jest wyłączona do czasu włączenia trybu rysowania)
    const canvas = document.querySelector('.player canvas') as HTMLCanvasElement;
    expect(canvas).not.toBeNull();
    expect(canvas.classList.contains('drawing')).toBe(false);
    await user.click(screen.getByRole('checkbox', { name: pl.review.drawMode }));
    expect(canvas.classList.contains('drawing')).toBe(true);
  });
});

describe('AdminPage – sekret TOTP i ostrzeżenie o krótkiej retencji', () => {
  it('pokazuje ostrzeżenie dla retencji 5 s oraz jednorazowy sekret TOTP po utworzeniu konta', async () => {
    const user = userEvent.setup();
    mockApi({ id: 'a1', login: 'admin', role: 'admin' }, (url, init) => {
      if (url === '/api/users' && init?.method === 'POST') {
        return { status: 201, body: { id: 'u9', login: 'nowy', role: 'editor', totp_secret: 'JBSWY3DPEHPK3PXP', otpauth_uri: 'otpauth://totp/RW:nowy?secret=JBSWY3DPEHPK3PXP' } };
      }
      return undefined;
    });
    mount('/admin');
    const retInput = await screen.findByLabelText(pl.admin.retentionLabel);
    await user.clear(retInput);
    await user.type(retInput, '5');
    expect(await screen.findByText(pl.admin.retentionWarn)).toBeInTheDocument();

    await user.type(screen.getByLabelText(pl.login.login), 'nowy');
    await user.type(screen.getByLabelText(pl.admin.password), 'silnehaslo1');
    await user.click(screen.getByRole('button', { name: pl.admin.createUser }));
    const box = await screen.findByRole('region', { name: pl.admin.totpTitle });
    expect(within(box).getByText('JBSWY3DPEHPK3PXP')).toBeInTheDocument();
  });
});

describe('RBAC i pozostałe widoki', () => {
  it('przekierowuje redaktora z /admin na /tasks oraz wyświetla alert planszy zastępczej na /live', async () => {
    mockApi({ id: 'e1', login: 'redaktor', role: 'editor' });
    mount('/admin');
    expect(await screen.findByRole('heading', { name: pl.tasks.title })).toBeInTheDocument();
  });
  it('wyświetla alert failsafe na /live', async () => {
    mockApi({ id: 'e1', login: 'redaktor', role: 'editor' });
    mount('/live');
    expect(await screen.findByText(pl.live.failsafe)).toBeInTheDocument();
    expect(screen.getByTestId('output-url')).toHaveTextContent('rtsp://localhost:8554/anon/l1');
  });
});
