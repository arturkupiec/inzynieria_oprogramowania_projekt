import { expect, test, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

type Role = 'editor' | 'restorer' | 'admin';

interface MockState {
  currentUser: { id: string; login: string; role: Role } | null;
  defaultRetentionS: number;
  tasks: Array<Record<string, unknown>>;
  tracksByTask: Record<string, Array<Record<string, unknown>>>;
  segmentsByTask: Record<string, Array<Record<string, unknown>>>;
}

/**
 * Installs a contract-accurate stateful API mock matching `docs/contracts/openapi.yaml`
 * unless `E2E_USE_LIVE_BACKEND=1` is set (when running against full `docker compose up`).
 */
async function installApiMockIfStandalone(page: Page): Promise<MockState | null> {
  if (process.env.E2E_USE_LIVE_BACKEND === '1') {
    return null;
  }

  const now = Math.floor(Date.now() / 1000);
  const initialTaskId = '11111111-2222-3333-4444-555555555555';

  const state: MockState = {
    currentUser: null,
    defaultRetentionS: 86400,
    tasks: [
      {
        id: initialTaskId,
        type: 'file',
        original_filename: 'wywiad_uliczny_720p.mp4',
        media_format: 'mp4',
        video_codec: 'h264',
        width: 1280,
        height: 720,
        fps: 25.0,
        scope_face: true,
        scope_txt: true,
        scope_voice: true,
        reporter_id: null,
        status: 'review',
        progress_pct: 100,
        error_message: null,
        retention_s: 86400,
        original_deleted: false,
        created_at: now - 120,
        finished_at: null,
        delete_at: null,
        rtsp_source_url: null,
        rtsp_output_url: null,
        has_result: false,
      },
    ],
    tracksByTask: {
      [initialTaskId]: [
        {
          id: 'aaaa1111-0000-0000-0000-000000000001',
          category: 'face',
          pseudonym: 'Osoba 1',
          is_reporter: false,
          boxes: [
            [0, 320, 180, 140, 170],
            [1, 322, 180, 140, 170],
          ],
          source: 'auto',
          enabled: true,
        },
        {
          id: 'aaaa1111-0000-0000-0000-000000000002',
          category: 'text',
          pseudonym: 'Tekst 1',
          is_reporter: false,
          boxes: [[0, 90, 580, 420, 52]],
          source: 'auto',
          enabled: true,
        },
      ],
    },
    segmentsByTask: {
      [initialTaskId]: [
        {
          id: 'bbbb2222-0000-0000-0000-000000000001',
          speaker: 'Osoba 1',
          start_ms: 400,
          end_ms: 1900,
          text: 'Nazywam się Jan Kowalski, PESEL 85051412356',
          pii_type: 'pesel',
          action: 'beep',
          source: 'auto',
          is_reporter: false,
        },
      ],
    },
  };

  await page.route('**/api/**', async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname;
    const method = req.method();

    const json = (status: number, body: unknown) =>
      route.fulfill({
        status,
        contentType: 'application/json; charset=utf-8',
        body: JSON.stringify(body),
      });

    if (path === '/api/auth/me' && method === 'GET') {
      if (!state.currentUser) {
        return json(401, { detail: 'Brak aktywnej sesji. Zaloguj się ponownie.' });
      }
      return json(200, state.currentUser);
    }

    if (path === '/api/auth/login' && method === 'POST') {
      const body = JSON.parse(req.postData() || '{}') as {
        login?: string;
        password?: string;
        totp_code?: string;
      };
      if (!body.totp_code || body.totp_code === '000000') {
        return json(401, { detail: 'Nieprawidłowy login, hasło lub kod TOTP.' });
      }
      const roleMap: Record<string, Role> = {
        redaktor: 'editor',
        admin: 'admin',
        uprawniony: 'restorer',
      };
      const role = roleMap[body.login || ''] || 'editor';
      state.currentUser = {
        id: `user-${role}`,
        login: body.login || 'redaktor',
        role,
      };
      return json(200, state.currentUser);
    }

    if (path === '/api/auth/logout' && method === 'POST') {
      state.currentUser = null;
      return route.fulfill({ status: 204, body: '' });
    }

    if (path === '/api/reporters' && method === 'GET') {
      return json(200, [
        {
          id: 'rep-0001',
          name: 'Anna Kowalska',
          photo_count: 3,
          voice_duration_s: 35.0,
          consent_at: now - 86400,
        },
      ]);
    }

    if (path === '/api/tasks' && method === 'GET') {
      return json(200, state.tasks);
    }

    if (path === '/api/tasks' && method === 'POST') {
      const newId = '22222222-3333-4444-5555-666666666666';
      const newTask = {
        id: newId,
        type: 'file',
        original_filename: 'nowy_reportaz_720p.mp4',
        media_format: 'mp4',
        video_codec: 'h264',
        width: 1280,
        height: 720,
        fps: 25.0,
        scope_face: true,
        scope_txt: true,
        scope_voice: true,
        reporter_id: null,
        status: 'review',
        progress_pct: 100,
        error_message: null,
        retention_s: 86400,
        original_deleted: false,
        created_at: now,
        finished_at: null,
        delete_at: null,
        rtsp_source_url: null,
        rtsp_output_url: null,
        has_result: false,
      };
      state.tasks.unshift(newTask);
      state.tracksByTask[newId] = [...state.tracksByTask[initialTaskId]];
      state.segmentsByTask[newId] = [...state.segmentsByTask[initialTaskId]];
      return json(201, newTask);
    }

    const taskMatch = path.match(/^\/api\/tasks\/([^/]+)$/);
    if (taskMatch && method === 'GET') {
      const t = state.tasks.find((x) => x.id === taskMatch[1]);
      return t ? json(200, t) : json(404, { detail: 'Nie znaleziono zadania.' });
    }

    const reviewMatch = path.match(/^\/api\/tasks\/([^/]+)\/review$/);
    if (reviewMatch && method === 'GET') {
      const tid = reviewMatch[1];
      const t = state.tasks.find((x) => x.id === tid);
      if (!t) return json(404, { detail: 'Nie znaleziono zadania.' });
      return json(200, {
        task: t,
        tracks: state.tracksByTask[tid] || [],
        speech_segments: state.segmentsByTask[tid] || [],
        preview_url: `/api/tasks/${tid}/preview`,
      });
    }

    const previewMatch = path.match(/^\/api\/tasks\/([^/]+)\/preview$/);
    if (previewMatch && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'video/mp4',
        body: Buffer.alloc(64),
      });
    }

    const corrMatch = path.match(/^\/api\/tasks\/([^/]+)\/corrections$/);
    if (corrMatch && method === 'POST') {
      const tid = corrMatch[1];
      const t = state.tasks.find((x) => x.id === tid)!;
      const body = JSON.parse(req.postData() || '{}') as {
        disabled_track_ids?: string[];
        enabled_track_ids?: string[];
        manual_tracks?: Array<{ category: string; frame: number; x: number; y: number; w: number; h: number }>;
        speech_updates?: Array<{ segment_id: string; action: 'keep' | 'beep' }>;
        manual_speech_beeps?: Array<{ start_ms: number; end_ms: number }>;
      };
      const tracks = state.tracksByTask[tid] || [];
      for (const tr of tracks) {
        if (body.disabled_track_ids?.includes(String(tr.id))) tr.enabled = false;
        if (body.enabled_track_ids?.includes(String(tr.id))) tr.enabled = true;
      }
      if (body.manual_tracks) {
        body.manual_tracks.forEach((m, idx) => {
          tracks.push({
            id: `manual-track-${idx + 1}`,
            category: m.category,
            pseudonym: `Osoba (ręczna) ${idx + 1}`,
            is_reporter: false,
            boxes: [[m.frame, m.x, m.y, m.w, m.h]],
            source: 'manual',
            enabled: true,
          });
        });
      }
      const segs = state.segmentsByTask[tid] || [];
      if (body.speech_updates) {
        for (const u of body.speech_updates) {
          const s = segs.find((x) => x.id === u.segment_id);
          if (s) s.action = u.action;
        }
      }
      if (body.manual_speech_beeps) {
        body.manual_speech_beeps.forEach((b, idx) => {
          segs.push({
            id: `manual-beep-${idx + 1}`,
            speaker: 'Ręczne wyciszenie',
            start_ms: b.start_ms,
            end_ms: b.end_ms,
            text: '[Ręczne wyciszenie]',
            pii_type: null,
            action: 'beep',
            source: 'manual',
            is_reporter: false,
          });
        });
      }
      return json(200, {
        task: t,
        tracks,
        speech_segments: segs,
        preview_url: `/api/tasks/${tid}/preview`,
      });
    }

    const approveMatch = path.match(/^\/api\/tasks\/([^/]+)\/approve$/);
    if (approveMatch && method === 'POST') {
      const tid = approveMatch[1];
      const t = state.tasks.find((x) => x.id === tid)!;
      t.status = 'approved';
      t.has_result = true;
      t.finished_at = now;
      return json(202, t);
    }

    const resultMatch = path.match(/^\/api\/tasks\/([^/]+)\/result$/);
    if (resultMatch && method === 'GET') {
      const t = state.tasks.find((x) => x.id === resultMatch[1]);
      if (!t || t.status !== 'approved') {
        return json(409, { detail: 'Plik wynikowy można pobrać dopiero po zatwierdzeniu zadania.' });
      }
      return route.fulfill({
        status: 200,
        contentType: 'video/mp4',
        body: Buffer.from('FAKE_APPROVED_MP4_STREAM'),
      });
    }

    if (path === '/api/live' && method === 'GET') {
      return json(200, []);
    }

    if (path.startsWith('/api/stats/tasks/') && method === 'GET') {
      const tid = path.split('/').pop();
      return json(200, {
        task_id: tid,
        faces: 3,
        plates: 1,
        texts: 2,
        words_removed: 4,
        frames: 50,
        fps: 25.0,
        rtf: 0.85,
        bytes_in: 1048576,
        duration_s: 2,
        processing_s: 1.7,
      });
    }

    if (path === '/api/stats/global' && method === 'GET') {
      return json(200, {
        from_ts: null,
        to_ts: null,
        tasks_count: state.tasks.length,
        file_tasks: state.tasks.length,
        live_tasks: 0,
        total_duration_s: 120,
        total_bytes_in: 10485760,
        total_words_removed: 14,
        total_faces: 9,
        total_plates: 3,
        total_texts: 5,
        total_frames: 3000,
        avg_fps: 28.4,
        avg_rtf: 0.88,
        total_processing_s: 105.6,
      });
    }

    if (path === '/api/stats/global/export.csv' && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'text/csv; charset=utf-8',
        body: '\uFEFFID zadania,Typ,Format\n1111,file,mp4\n',
      });
    }

    if (path === '/api/users' && method === 'GET') {
      return json(200, [
        { id: 'u1', login: 'admin', role: 'admin', failed_attempts: 0, locked_until: null, created_at: now },
        { id: 'u2', login: 'redaktor', role: 'editor', failed_attempts: 0, locked_until: null, created_at: now },
      ]);
    }

    if (path === '/api/settings/retention' && method === 'GET') {
      return json(200, { default_retention_s: state.defaultRetentionS });
    }

    if (path === '/api/restore/tasks' && method === 'GET') {
      return json(200, [
        {
          task_id: initialTaskId,
          original_filename: 'wywiad_uliczny_720p.mp4',
          media_format: 'mp4',
          owner_login: 'redaktor',
          created_at: now - 120,
          finished_at: now - 60,
          delete_at: now + 3600,
        },
      ]);
    }

    if (path === '/api/audit' && method === 'GET') {
      return json(200, {
        items: [
          {
            id: 'ev-1',
            user_id: 'u1',
            user_login: 'admin',
            action: 'login_success',
            task_id: null,
            timestamp: now - 30,
            ip: '127.0.0.1',
            details: null,
          },
        ],
        total: 1,
        limit: 100,
        offset: 0,
      });
    }

    return json(200, {});
  });

  return state;
}

async function expectZeroWcag21AaViolations(page: Page, viewLabel: string): Promise<void> {
  const results = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze();

  expect(
    results.violations,
    `Wykryto naruszenia WCAG 2.1 AA na widoku "${viewLabel}": ${JSON.stringify(results.violations, null, 2)}`
  ).toEqual([]);
}

test.describe('T-18: Zgodność z WCAG 2.1 AA (axe-core, klawiatura, kontrast) oraz pełny przepływ Redaktora', () => {
  test('T-18: 0 błędów axe-core WCAG 2.1 AA na wszystkich widokach, język polski, skip-link, focus klawiatury i kontrast >= 4.5:1', async ({
    page,
  }) => {
    await installApiMockIfStandalone(page);

    // 1. LoginPage WCAG 2.1 AA + <html lang="pl"> + skip-link keyboard navigation
    await page.goto('/login');
    await expect(page.locator('html')).toHaveAttribute('lang', 'pl');
    await expect(page.getByRole('heading', { level: 1, name: 'Logowanie' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'LoginPage');

    // Verify skip-link ("Przejdź do głównej treści") is first Tab stop and jumps focus to #main
    await page.keyboard.press('Tab');
    const skipLink = page.getByRole('link', { name: 'Przejdź do głównej treści' });
    await expect(skipLink).toBeFocused();

    // Verify visible focus ring (>= 2px outline width) and contrast >= 4.5:1 on primary heading/text
    const styleMetrics = await page.evaluate(() => {
      const active = document.activeElement as HTMLElement | null;
      const activeOutline = active ? parseFloat(getComputedStyle(active).outlineWidth || '0') : 0;

      const parseRgb = (raw: string): [number, number, number] => {
        const m = raw.match(/(\d+(?:\.\d+)?)/g);
        return m ? [Number(m[0]), Number(m[1]), Number(m[2])] : [0, 0, 0];
      };
      const relLum = ([r, g, b]: [number, number, number]): number => {
        const chan = [r, g, b].map((v) => {
          const s = v / 255;
          return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
        });
        return 0.2126 * chan[0] + 0.7152 * chan[1] + 0.0722 * chan[2];
      };

      const h1 = document.querySelector('h1')!;
      const fg = parseRgb(getComputedStyle(h1).color);
      const bg = parseRgb(getComputedStyle(document.body).backgroundColor);
      const l1 = Math.max(relLum(fg), relLum(bg));
      const l2 = Math.min(relLum(fg), relLum(bg));
      const contrastRatio = (l1 + 0.05) / (l2 + 0.05);

      return { activeOutline, contrastRatio };
    });

    expect(styleMetrics.activeOutline).toBeGreaterThanOrEqual(2);
    expect(styleMetrics.contrastRatio).toBeGreaterThanOrEqual(4.5);

    await page.keyboard.press('Enter');
    await expect(page.locator('main#main')).toBeFocused();

    // 2. Editor views: TasksPage, ReviewPage, LivePage, StatsPage
    await page.getByLabel('Login').fill('redaktor');
    await page.getByLabel('Hasło').fill('Redaktor!ChangeMe2026');
    await page.getByLabel(/Kod TOTP/i).fill('123456');
    await page.getByRole('button', { name: 'Zaloguj się' }).click();

    await expect(page.getByRole('heading', { level: 1, name: 'Zadania anonimizacji' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'TasksPage');

    await page.getByRole('link', { name: /Przegląd/ }).first().click();
    await expect(page.getByRole('heading', { level: 1, name: /Przegląd zadania/ })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'ReviewPage');

    await page.getByRole('link', { name: 'Transmisja na żywo' }).click();
    await expect(page.getByRole('heading', { level: 1, name: /Transmisja na żywo/ })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'LivePage');

    await page.getByRole('link', { name: 'Statystyki' }).click();
    await expect(page.getByRole('heading', { level: 1, name: 'Statystyki' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'StatsPage');

    await page.getByRole('button', { name: 'Wyloguj' }).click();

    // 3. Admin views: AdminPage, ReportersPage, AuditPage
    await page.getByLabel('Login').fill('admin');
    await page.getByLabel('Hasło').fill('Admin!ChangeMe2026');
    await page.getByLabel(/Kod TOTP/i).fill('123456');
    await page.getByRole('button', { name: 'Zaloguj się' }).click();

    await expect(page.getByRole('heading', { level: 1, name: 'Administracja' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'AdminPage');

    await page.getByRole('link', { name: 'Reporterzy' }).click();
    await expect(page.getByRole('heading', { level: 1, name: 'Profile reporterów' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'ReportersPage');

    await page.getByRole('link', { name: 'Dziennik audytu' }).click();
    await expect(page.getByRole('heading', { level: 1, name: 'Dziennik audytu' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'AuditPage');

    await page.getByRole('button', { name: 'Wyloguj' }).click();

    // 4. Restorer view: RestorePage
    await page.getByLabel('Login').fill('uprawniony');
    await page.getByLabel('Hasło').fill('Uprawniony!ChangeMe2026');
    await page.getByLabel(/Kod TOTP/i).fill('123456');
    await page.getByRole('button', { name: 'Zaloguj się' }).click();

    await expect(page.getByRole('heading', { level: 1, name: 'Odtwarzanie oryginałów' })).toBeVisible();
    await expectZeroWcag21AaViolations(page, 'RestorePage');
  });

  test('Pełny przepływ Redaktora: logowanie 2FA -> walidacja MP3 (T-04) -> import MP4 -> przegląd, korekty masek i mowy -> zatwierdzenie (T-12) -> statystyki CSV', async ({
    page,
  }) => {
    await installApiMockIfStandalone(page);

    await page.goto('/login');
    await page.getByLabel('Login').fill('redaktor');
    await page.getByLabel('Hasło').fill('Redaktor!ChangeMe2026');
    await page.getByLabel(/Kod TOTP/i).fill('654321');
    await page.getByRole('button', { name: 'Zaloguj się' }).click();

    await expect(page.getByRole('heading', { level: 1, name: 'Zadania anonimizacji' })).toBeVisible();

    // T-04: Selecting an .mp3 file automatically unchecks & disables FACE and TXT checkboxes
    const fileInput = page.locator('#file-input');
    await fileInput.setInputFiles({
      name: 'nagranie_radiowe.mp3',
      mimeType: 'audio/mpeg',
      buffer: Buffer.from([0xff, 0xfb, 0x90, 0x64, ...new Array(413).fill(0)]),
    });

    const faceCheckbox = page.getByRole('checkbox', { name: /FACE/i });
    const txtCheckbox = page.getByRole('checkbox', { name: /TXT/i });
    const voiceCheckbox = page.getByRole('checkbox', { name: /VOICE/i });

    await expect(faceCheckbox).not.toBeChecked();
    await expect(faceCheckbox).toBeDisabled();
    await expect(txtCheckbox).not.toBeChecked();
    await expect(txtCheckbox).toBeDisabled();
    await expect(voiceCheckbox).toBeChecked();

    // Now select a valid .mp4 video file and import
    await fileInput.setInputFiles({
      name: 'nowy_reportaz_720p.mp4',
      mimeType: 'video/mp4',
      buffer: Buffer.from('000000186674797069736f6d0000020069736f6d69736f32', 'hex'),
    });
    await expect(faceCheckbox).toBeEnabled();
    await expect(txtCheckbox).toBeEnabled();

    await page.getByRole('button', { name: 'Importuj' }).click();
    await expect(page.getByRole('cell', { name: 'nowy_reportaz_720p.mp4' })).toBeVisible();

    // Navigate to ReviewPage
    await page.getByRole('link', { name: /Przegląd: nowy_reportaz_720p\.mp4/ }).click();
    await expect(page.getByRole('heading', { level: 1, name: /Przegląd zadania/ })).toBeVisible();

    // WF-23 / T-12: Download button MUST be disabled before approval
    const downloadBtn = page.getByRole('button', { name: 'Pobierz plik wynikowy' });
    await expect(downloadBtn).toBeDisabled();

    // Disable false-positive text mask ("Tekst 1") and add a manual face mask via keyboard-accessible form
    await page.getByRole('checkbox', { name: /Tekst 1/ }).click();
    await page.getByLabel('Klatka').fill('5');
    await page.getByLabel('X (px)').fill('420');
    await page.getByLabel('Y (px)').fill('190');
    await page.getByLabel('Szerokość (px)').fill('130');
    await page.getByLabel('Wysokość (px)').fill('150');
    await page.getByRole('button', { name: 'Dodaj maskę' }).click();

    await page.getByRole('button', { name: 'Zapisz korekty' }).click();
    await expect(page.getByText('Korekty zapisane.')).toBeVisible();

    // Approve task -> download button becomes enabled!
    await page.getByRole('button', { name: 'Zatwierdź do publikacji' }).click();
    await expect(downloadBtn).toBeEnabled();

    // Verify Statistics & CSV export button
    await page.getByRole('link', { name: 'Statystyki' }).click();
    await expect(page.getByRole('heading', { level: 1, name: 'Statystyki' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Eksportuj do CSV' })).toBeVisible();
  });
});
