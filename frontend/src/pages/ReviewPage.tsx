import { useCallback, useEffect, useRef, useState, type FormEvent, type MouseEvent } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { api, saveBlob } from '../api';
import { Btn, Check, Field, Msg, SelectField, errText, fmtCountdown, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { Category, Corrections, Review, SpeechSegment, Track } from '../types';

const trackName = (t: Track) => t.pseudonym ?? t.label ?? t.category;
const PII_PL: Record<string, string> = {
  person_name: 'imię i nazwisko', pesel: 'PESEL', address: 'adres', phone: 'telefon', email: 'e-mail',
  document_number: 'nr dokumentu', bank_account: 'konto bankowe', license_plate: 'tablica', birth_date: 'data urodzenia',
};

export function ReviewPage() {
  usePageTitle(pl.review.title);
  const { id = '' } = useParams();
  const nav = useNavigate();
  const [data, setData] = useState<Review | null>(null);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [segs, setSegs] = useState<SpeechSegment[]>([]);
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  const [speechDiff, setSpeechDiff] = useState<Record<string, 'keep' | 'beep'>>({});
  const [manualTracks, setManualTracks] = useState<NonNullable<Corrections['manual_tracks']>>([]);
  const [manualBeeps, setManualBeeps] = useState<NonNullable<Corrections['manual_speech_beeps']>>([]);
  const [cat, setCat] = useState<Category>('face');
  const [frame, setFrame] = useState('0');
  const [mx, setMx] = useState('0');
  const [my, setMy] = useState('0');
  const [mw, setMw] = useState('120');
  const [mh, setMh] = useState('120');
  const [startMs, setStartMs] = useState('0');
  const [endMs, setEndMs] = useState('1000');
  const [curTime, setCurTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [drawMode, setDrawMode] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [previewVer, setPreviewVer] = useState(0);
  const [refreshingPreview, setRefreshingPreview] = useState(false);
  const [nowTs, setNowTs] = useState(() => Math.floor(Date.now() / 1000));
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');
  const [busy, setBusy] = useState(false);

  const mediaRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const apply = useCallback((r: Review) => {
    setData(r); setTracks(r.tracks ?? []); setSegs(r.speech_segments ?? []);
    if (r.preview_version) setPreviewVer(r.preview_version);
    setToggled({}); setSpeechDiff({}); setManualTracks([]); setManualBeeps([]);
  }, []);

  const load = useCallback(() => api.review(id).then(apply).catch((e) => setError(errText(e))), [id, apply]);
  useEffect(() => { load(); }, [load]);

  const task = data?.task;
  const fps = task?.fps || 25;
  const vw = task?.width || (mediaRef.current as HTMLVideoElement | null)?.videoWidth || 1280;
  const vh = task?.height || (mediaRef.current as HTMLVideoElement | null)?.videoHeight || 720;
  const isAudio = task?.media_format === 'mp3';
  const curFrame = Math.max(0, Math.round(curTime * fps));
  const approved = task?.status === 'approved';
  const rendering = task?.status === 'rendering';
  const remainingRetS = task?.delete_at ? Math.max(0, task.delete_at - nowTs) : null;
  const canCreateNewVersion = !!approved && !task?.original_deleted && (remainingRetS === null || remainingRetS > 0);

  // Odświeżanie licznika retencji co 1 s po zatwierdzeniu zadania.
  useEffect(() => {
    if (!approved || !task?.delete_at || task.original_deleted) return;
    setNowTs(Math.floor(Date.now() / 1000));
    const t = setInterval(() => setNowTs(Math.floor(Date.now() / 1000)), 1000);
    return () => clearInterval(t);
  }, [approved, task?.delete_at, task?.original_deleted]);

  // Jeśli zadanie się renderuje, odpytujemy status co 2 s aż do approved/failed.
  useEffect(() => {
    if (!rendering) return;
    const t = setInterval(() => {
      api.task(id).then((tk) => {
        setData((prev) => (prev ? { ...prev, task: tk } : prev));
        if (tk.status === 'approved') setOk(pl.review.approved);
        if (tk.status === 'failed' && tk.error_message) setError(tk.error_message);
      }).catch(() => undefined);
    }, 2000);
    return () => clearInterval(t);
  }, [rendering, id]);

  // Rysowanie nakładki masek i pseudonimów na <canvas>.
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    c.width = vw; c.height = vh;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, vw, vh);
    if (!showOverlay && !drawMode && !drag) return;
    ctx.font = 'bold 18px sans-serif';
    ctx.lineWidth = 3;
    if (showOverlay) {
      for (const tr of tracks) {
        const box = tr.boxes.find((b) => Math.abs(b[0] - curFrame) <= 1);
        if (!box) continue;
        const [, x, y, w, h] = box;
        const on = tr.enabled && !tr.is_reporter;
        ctx.strokeStyle = tr.is_reporter ? '#18a558' : on ? '#ffb703' : '#999999';
        if (on) { ctx.fillStyle = 'rgba(0,0,0,0.45)'; ctx.fillRect(x, y, w, h); }
        ctx.strokeRect(x, y, w, h);
        const label = trackName(tr);
        ctx.fillStyle = '#000'; ctx.fillRect(x, Math.max(0, y - 24), ctx.measureText(label).width + 10, 24);
        ctx.fillStyle = '#fff'; ctx.fillText(label, x + 5, Math.max(18, y - 6));
      }
      for (const m of manualTracks) {
        if (curFrame < m.frame) continue;
        ctx.strokeStyle = '#ff4d6d'; ctx.strokeRect(m.x, m.y, m.w, m.h);
      }
    }
    if (drag) {
      ctx.strokeStyle = '#00e5ff';
      ctx.strokeRect(Math.min(drag.x0, drag.x1), Math.min(drag.y0, drag.y1), Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
    }
  }, [tracks, manualTracks, curFrame, vw, vh, drag, showOverlay, drawMode]);

  function toVideoCoords(e: MouseEvent<HTMLCanvasElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.round(((e.clientX - r.left) / (r.width || 1)) * vw)),
      y: Math.max(0, Math.round(((e.clientY - r.top) / (r.height || 1)) * vh)),
    };
  }
  function onDown(e: MouseEvent<HTMLCanvasElement>) {
    if (!drawMode) return;
    const p = toVideoCoords(e);
    setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
  }
  function onMove(e: MouseEvent<HTMLCanvasElement>) {
    if (!drawMode || !drag) return;
    const p = toVideoCoords(e);
    setDrag({ ...drag, x1: p.x, y1: p.y });
  }
  function onUp() {
    if (!drawMode || !drag) return;
    const x = Math.min(drag.x0, drag.x1), y = Math.min(drag.y0, drag.y1);
    const w = Math.abs(drag.x1 - drag.x0), h = Math.abs(drag.y1 - drag.y0);
    setDrag(null);
    if (w >= 4 && h >= 4) {
      setFrame(String(curFrame)); setMx(String(x)); setMy(String(y)); setMw(String(w)); setMh(String(h));
      setManualTracks((p) => [...p, { category: cat, frame: curFrame, x, y, w, h }]);
    }
  }

  function toggleTrack(tr: Track, enabled: boolean) {
    setTracks((p) => p.map((t) => (t.id === tr.id ? { ...t, enabled } : t)));
    setToggled((p) => ({ ...p, [tr.id]: enabled }));
  }
  function toggleSeg(s: SpeechSegment, action: 'keep' | 'beep') {
    setSegs((p) => p.map((x) => (x.id === s.id ? { ...x, action } : x)));
    setSpeechDiff((p) => ({ ...p, [s.id]: action }));
  }
  function addManualMask(e: FormEvent) {
    e.preventDefault(); setError('');
    const f = Number(frame), x = Number(mx), y = Number(my), w = Number(mw), h = Number(mh);
    if (![f, x, y, w, h].every(Number.isFinite) || f < 0 || w < 1 || h < 1) { setError(pl.review.invalidRect); return; }
    setManualTracks((p) => [...p, { category: cat, frame: Math.round(f), x: Math.round(x), y: Math.round(y), w: Math.round(w), h: Math.round(h) }]);
  }
  function addBeep(e: FormEvent) {
    e.preventDefault(); setError('');
    const s = Math.round(Number(startMs)), en = Math.round(Number(endMs));
    if (!Number.isFinite(s) || !Number.isFinite(en) || s < 0 || en <= s) { setError(pl.review.invalidRange); return; }
    setManualBeeps((p) => [...p, { start_ms: s, end_ms: en }]);
  }

  function buildPayload(): Corrections | null {
    const enabled_track_ids = Object.entries(toggled).filter(([, v]) => v).map(([k]) => k);
    const disabled_track_ids = Object.entries(toggled).filter(([, v]) => !v).map(([k]) => k);
    const speech_updates = Object.entries(speechDiff).map(([segment_id, action]) => ({ segment_id, action }));
    if (!enabled_track_ids.length && !disabled_track_ids.length && !manualTracks.length && !speech_updates.length && !manualBeeps.length) return null;
    return { enabled_track_ids, disabled_track_ids, manual_tracks: manualTracks, speech_updates, manual_speech_beeps: manualBeeps };
  }

  // Po zapisaniu korekt odpytujemy preview_version aż worker przeliczy podgląd wideo.
  useEffect(() => {
    if (!refreshingPreview) return;
    const initialVer = data?.preview_version ?? 0;
    let attempts = 0;
    const timer = setInterval(async () => {
      attempts += 1;
      try {
        const rev = await api.review(id);
        if (rev.preview_version && rev.preview_version !== initialVer) {
          const resumeAt = mediaRef.current?.currentTime ?? 0;
          apply(rev);
          setPreviewVer(rev.preview_version);
          setRefreshingPreview(false);
          setOk(pl.review.previewReady);
          setTimeout(() => { if (mediaRef.current) mediaRef.current.currentTime = resumeAt; }, 150);
          clearInterval(timer);
          return;
        }
      } catch { /* ignore transient poll errors */ }
      if (attempts >= 30) {
        setRefreshingPreview(false);
        clearInterval(timer);
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [refreshingPreview, id, data?.preview_version, apply]);

  async function save() {
    setError(''); setOk('');
    const p = buildPayload() ?? {};
    setBusy(true);
    try {
      const res = await api.corrections(id, p);
      if (res && typeof res === 'object' && 'task' in (res as object)) apply(res as Review); else await load();
      const hasChanges = Object.keys(p).length > 0;
      if (hasChanges) {
        setRefreshingPreview(true);
        setOk(pl.review.refreshingPreview);
      } else {
        setOk(pl.review.saved);
      }
    } catch (err) { setError(errText(err)); } finally { setBusy(false); }
  }

  async function approve() {
    setError(''); setOk(''); setBusy(true);
    try {
      const pending = buildPayload();
      if (pending) await api.corrections(id, pending);
      const r = await api.approve(id);
      const next = (r && typeof r === 'object' && 'status' in (r as object)) ? (r as Review['task']) : await api.task(id);
      setData((prev) => (prev ? { ...prev, task: next } : prev));
      setOk(next.status === 'approved' ? pl.review.approved : pl.review.approving);
    } catch (err) { setError(errText(err)); } finally { setBusy(false); }
  }

  async function download() {
    if (!approved) return;
    setError('');
    try { await saveBlob(await api.result(id), task?.original_filename ?? `wynik-${id}`); }
    catch (err) { setError(errText(err)); }
  }

  async function createNewVersion() {
    setError(''); setOk(''); setBusy(true);
    try {
      const next = await api.newVersion(id);
      nav(`/tasks/${next.id}/review`);
    } catch (err) { setError(errText(err)); } finally { setBusy(false); }
  }

  function togglePlay() {
    const el = mediaRef.current;
    if (!el) return;
    if (el.paused) el.play().catch(() => undefined); else el.pause();
  }
  function seekBy(deltaS: number) {
    const el = mediaRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, el.currentTime + deltaS);
  }
  function manualRefreshPreview() {
    const resumeAt = mediaRef.current?.currentTime ?? 0;
    setPreviewVer(Date.now());
    load().then(() => {
      setTimeout(() => { if (mediaRef.current) mediaRef.current.currentTime = resumeAt; }, 150);
    });
  }

  const maxFrame = Math.max(1, ...tracks.flatMap((t) => t.boxes.map((b) => b[0])), curFrame);
  const basePreview = data?.preview_url || api.previewUrl(id);
  const previewSrc = previewVer ? `${basePreview}?v=${previewVer}` : basePreview;

  return (
    <>
      <p><Link to="/tasks">{pl.review.back}</Link></p>
      <h1>{pl.review.title}{task?.original_filename ? `: ${task.original_filename}` : ''}</h1>
      {task && <p><span className={`badge ${task.status}`}>{pl.status[task.status] ?? task.status}</span></p>}
      <Msg kind="error">{error}</Msg>
      <Msg kind="ok">{ok}</Msg>

      <h2>{pl.review.player}</h2>
      {isAudio ? (
        <audio ref={(el) => { mediaRef.current = el; }} controls src={previewSrc} aria-label={pl.review.audio}
          onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
          onTimeUpdate={(e) => setCurTime(e.currentTarget.currentTime)} />
      ) : (
        <div className="player">
          <video ref={(el) => { mediaRef.current = el; }} controls src={previewSrc} aria-label={pl.review.video}
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onTimeUpdate={(e) => setCurTime(e.currentTarget.currentTime)} />
          <canvas ref={canvasRef} className={drawMode ? 'drawing' : undefined} aria-hidden="true"
            onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp} />
        </div>
      )}
      <div className="row" style={{ marginTop: '0.5rem' }}>
        <Btn variant="secondary" onPress={togglePlay}>{playing ? pl.review.pause : pl.review.play}</Btn>
        <Btn variant="secondary" onPress={() => seekBy(-1)}>{pl.review.back1s}</Btn>
        <Btn variant="secondary" onPress={() => seekBy(1)}>{pl.review.fwd1s}</Btn>
        <Btn variant="secondary" onPress={manualRefreshPreview}>{pl.review.refreshPreview}</Btn>
        {!isAudio && (
          <>
            <Check isSelected={showOverlay} onChange={setShowOverlay}>{pl.review.showOverlay}</Check>
            <Check isSelected={drawMode} onChange={setDrawMode}>{pl.review.drawMode}</Check>
          </>
        )}
      </div>

      {!isAudio && (
        <>
          <h2>{pl.review.timeline}</h2>
          {tracks.length === 0 ? <p>{pl.review.timelineEmpty}</p> : (
            <div className="timeline" role="list" aria-label={pl.review.timeline}>
              {tracks.map((tr) => {
                const frames = tr.boxes.map((b) => b[0]);
                const f0 = Math.min(...frames, 0), f1 = Math.max(...frames, 0);
                const left = (f0 / maxFrame) * 100, width = Math.max(2, ((f1 - f0 + 1) / maxFrame) * 100);
                return (
                  <div key={tr.id} role="listitem">
                    <Btn variant="secondary" onPress={() => { if (mediaRef.current) mediaRef.current.currentTime = f0 / fps; }}>
                      {trackName(tr)} ({f0}–{f1})
                    </Btn>
                    <div className="lane" aria-hidden="true"><div className={`seg ${tr.enabled ? '' : 'off'}`} style={{ left: `${left}%`, width: `${width}%` }} /></div>
                  </div>
                );
              })}
            </div>
          )}

          <div className="grid2">
            <section aria-labelledby="masks-h">
              <h2 id="masks-h">{pl.review.masks}</h2>
              {tracks.length === 0 ? <p>{pl.review.masksEmpty}</p> : (
                <ul>
                  {tracks.map((tr) => (
                    <li key={tr.id}>
                      {tr.is_reporter ? <span>{trackName(tr)} – {pl.review.reporterTrack}</span> : (
                        <Check isSelected={tr.enabled} onChange={(v) => toggleTrack(tr, v)}>
                          {trackName(tr)} ({pl.review.categories[tr.category] ?? tr.category})
                        </Check>
                      )}
                    </li>
                  ))}
                </ul>
              )}
              {manualTracks.length > 0 && (
                <>
                  <h3>{pl.review.pendingManual}</h3>
                  <ul>{manualTracks.map((m, i) => (
                    <li key={i} className="row">
                      <span>{pl.review.categories[m.category]} kl.{m.frame} [{m.x},{m.y},{m.w}×{m.h}]</span>
                      <Btn variant="secondary" onPress={() => setManualTracks((p) => p.filter((_, j) => j !== i))}>{pl.review.removePending}</Btn>
                    </li>
                  ))}</ul>
                </>
              )}
            </section>

            <section aria-labelledby="mm-h">
              <h2 id="mm-h">{pl.review.manualMask}</h2>
              <p>{pl.review.manualHelp}</p>
              <form onSubmit={addManualMask}>
                <SelectField id="m-cat" label={pl.review.category} value={cat} onChange={(v) => setCat(v as Category)}>
                  {(['face', 'plate', 'text'] as Category[]).map((c) => <option key={c} value={c}>{pl.review.categories[c]}</option>)}
                </SelectField>
                <Field label={pl.review.frame} value={frame} onChange={setFrame} inputMode="numeric" />
                <p><Btn variant="secondary" onPress={() => setFrame(String(curFrame))}>{pl.review.currentFrame} ({curFrame})</Btn></p>
                <Field label={pl.review.x} value={mx} onChange={setMx} inputMode="numeric" />
                <Field label={pl.review.y} value={my} onChange={setMy} inputMode="numeric" />
                <Field label={pl.review.w} value={mw} onChange={setMw} inputMode="numeric" />
                <Field label={pl.review.h} value={mh} onChange={setMh} inputMode="numeric" />
                <Btn type="submit">{pl.review.addMask}</Btn>
              </form>
            </section>
          </div>
        </>
      )}

      <h2>{pl.review.transcript}</h2>
      {segs.length === 0 ? <p>{pl.review.transcriptEmpty}</p> : (
        <div className="transcript">
          {segs.map((s) => (
            <div key={s.id} className="seg row">
              <Btn variant="secondary" onPress={() => { if (mediaRef.current) mediaRef.current.currentTime = s.start_ms / 1000; }}>
                {(s.start_ms / 1000).toFixed(1)}s
              </Btn>
              <strong>{s.speaker}:</strong>
              <span>{s.pii_type ? <mark>{s.text} ({PII_PL[s.pii_type] ?? pl.review.pii})</mark> : s.text}</span>
              <Btn variant={s.action === 'beep' ? undefined : 'secondary'}
                aria-pressed={s.action === 'beep'}
                onPress={() => toggleSeg(s, s.action === 'beep' ? 'keep' : 'beep')}>
                {s.action === 'beep' ? pl.review.beep : pl.review.keep}
              </Btn>
            </div>
          ))}
        </div>
      )}

      <h3>{pl.review.manualBeep}</h3>
      <form onSubmit={addBeep} className="row">
        <Field label={pl.review.startMs} value={startMs} onChange={setStartMs} inputMode="numeric" />
        <Field label={pl.review.endMs} value={endMs} onChange={setEndMs} inputMode="numeric" />
        <Btn type="submit">{pl.review.addBeep}</Btn>
      </form>
      {manualBeeps.length > 0 && (
        <ul>{manualBeeps.map((b, i) => (
          <li key={i} className="row">
            <span>{b.start_ms}–{b.end_ms} ms</span>
            <Btn variant="secondary" onPress={() => setManualBeeps((p) => p.filter((_, j) => j !== i))}>{pl.review.removePending}</Btn>
          </li>
        ))}</ul>
      )}

      <hr />
      <div className="row">
        <Btn variant="secondary" isDisabled={busy || rendering || approved} onPress={save}>{pl.review.saveCorrections}</Btn>
        <Btn isDisabled={busy || rendering || approved} onPress={approve}>{pl.review.approve}</Btn>
        <Btn variant="secondary" isDisabled={!approved} onPress={download}>{pl.review.download}</Btn>
        {approved && (
          <Btn variant="secondary" isDisabled={busy || !canCreateNewVersion} onPress={createNewVersion}>
            {busy ? pl.review.creatingVersion : pl.review.newVersion}
          </Btn>
        )}
      </div>
      {!approved && <p>{pl.review.downloadDisabled}</p>}
      {approved && (
        <p className={canCreateNewVersion ? 'msg warn' : 'msg error'}>
          {task?.original_deleted || remainingRetS === 0
            ? pl.review.retentionExpired
            : remainingRetS !== null
              ? `${pl.review.retentionTimer}: ${fmtCountdown(remainingRetS)}`
              : pl.review.newVersion}
        </p>
      )}
    </>
  );
}
