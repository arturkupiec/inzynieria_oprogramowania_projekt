import { useCallback, useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api } from '../api';
import { Btn, Check, Field, Msg, SelectField, errText, fmtCountdown, fmtTime, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { Reporter, Task } from '../types';

export const isAudioFile = (name: string) => /\.mp3$/i.test(name);
const okType = (name: string) => /\.(mp4|mov|mp3)$/i.test(name);

export function TasksPage() {
  usePageTitle(pl.tasks.title);
  const nav = useNavigate();
  const [file, setFile] = useState<File | null>(null);
  const [face, setFace] = useState(true);
  const [txt, setTxt] = useState(true);
  const [voice, setVoice] = useState(true);
  const [reporter, setReporter] = useState('');
  const [retention, setRetention] = useState('');
  const [retErr, setRetErr] = useState('');
  const [reporters, setReporters] = useState<Reporter[]>([]);
  const [tasks, setTasks] = useState<Task[]>([]);
  const [nowTs, setNowTs] = useState(() => Math.floor(Date.now() / 1000));
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const audio = !!file && isAudioFile(file.name);

  const load = useCallback(() => api.tasks().then(setTasks).catch((e) => setError(errText(e))), []);
  useEffect(() => {
    load();
    api.reporters().then(setReporters).catch(() => undefined);
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [load]);

  useEffect(() => {
    const hasCountdown = tasks.some((t) => t.status === 'approved' && !t.original_deleted && !!t.delete_at);
    if (!hasCountdown) return;
    setNowTs(Math.floor(Date.now() / 1000));
    const t = setInterval(() => setNowTs(Math.floor(Date.now() / 1000)), 1000);
    return () => clearInterval(t);
  }, [tasks]);

  function pick(f: File | null) {
    setOk('');
    if (f && !okType(f.name)) { setFile(null); setError(pl.tasks.badType); return; }
    setError('');
    setFile(f);
    if (f && isAudioFile(f.name)) { setFace(false); setTxt(false); setVoice(true); }
  }
  function onDrop(e: DragEvent) {
    e.preventDefault(); setOver(false);
    pick(e.dataTransfer.files?.[0] ?? null);
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(''); setOk(''); setRetErr('');
    if (!file) { setError(pl.tasks.noFileError); return; }
    const f = audio ? false : face, t = audio ? false : txt;
    if (!f && !t && !voice) { setError(pl.tasks.noScopeError); return; }
    let ret: number | undefined;
    if (retention.trim()) {
      ret = Number(retention);
      if (!Number.isInteger(ret) || ret < 5 || ret > 604800) { setRetErr(pl.tasks.retentionRange); return; }
    }
    const fd = new FormData();
    fd.append('file', file);
    fd.append('scope_face', String(f));
    fd.append('scope_txt', String(t));
    fd.append('scope_voice', String(voice));
    if (reporter) fd.append('reporter_id', reporter);
    if (ret !== undefined) fd.append('retention_s', String(ret));
    setBusy(true);
    try {
      await api.createTask(fd);
      setOk(pl.tasks.imported); setFile(null);
      if (input.current) input.current.value = '';
      load();
    } catch (err) { setError(errText(err)); } finally { setBusy(false); }
  }

  async function del(id: string) {
    if (!window.confirm(pl.tasks.deleteConfirm)) return;
    try { await api.deleteTask(id); setOk(pl.tasks.deleted); load(); } catch (err) { setError(errText(err)); }
  }
  async function cloneVersion(id: string) {
    setError('');
    try { const next = await api.newVersion(id); nav(`/tasks/${next.id}/review`); }
    catch (err) { setError(errText(err)); }
  }

  return (
    <>
      <h1>{pl.tasks.title}</h1>
      <h2>{pl.tasks.newTask}</h2>
      <form onSubmit={submit} noValidate>
        <div className={`dropzone ${over ? 'over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={onDrop}>
          <p>{pl.tasks.dropzone}</p>
          <input ref={input} id="file-input" className="visually-hidden" type="file" accept=".mp4,.mov,.mp3,video/mp4,video/quicktime,audio/mpeg"
            onChange={(e) => pick(e.target.files?.[0] ?? null)} aria-label={pl.tasks.chooseFile} />
          <Btn variant="secondary" onPress={() => input.current?.click()}>{pl.tasks.chooseFile}</Btn>
          <p>{pl.tasks.selectedFile}: <strong>{file ? file.name : pl.tasks.noFile}</strong></p>
        </div>

        <fieldset>
          <legend>{pl.tasks.scope}</legend>
          <Check isSelected={audio ? false : face} onChange={setFace} isDisabled={audio}>{pl.tasks.face}</Check>
          <Check isSelected={audio ? false : txt} onChange={setTxt} isDisabled={audio}>{pl.tasks.txt}</Check>
          <Check isSelected={voice} onChange={setVoice}>{pl.tasks.voice}</Check>
          {audio && <p>{pl.tasks.audioScopeNote}</p>}
        </fieldset>

        <SelectField id="reporter" label={pl.tasks.reporter} value={reporter} onChange={setReporter}>
          <option value="">{pl.tasks.noReporter}</option>
          {reporters.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </SelectField>
        <Field label={pl.tasks.retention} value={retention} onChange={setRetention} inputMode="numeric" hint={pl.tasks.retentionHint} error={retErr} />
        <Msg kind="error">{error}</Msg>
        <Msg kind="ok">{ok}</Msg>
        <Btn type="submit" isDisabled={busy}>{busy ? pl.tasks.importing : pl.tasks.import}</Btn>
      </form>

      <h2>{pl.tasks.listTitle}</h2>
      <p>{pl.tasks.autoRefresh}</p>
      {tasks.length === 0 ? <p>{pl.tasks.empty}</p> : (
        <table>
          <caption className="visually-hidden">{pl.tasks.listTitle}</caption>
          <thead><tr>
            <th scope="col">{pl.tasks.colFile}</th><th scope="col">{pl.tasks.colStatus}</th><th scope="col">{pl.tasks.colProgress}</th>
            <th scope="col">{pl.tasks.colCreated}</th><th scope="col">{pl.tasks.colActions}</th>
          </tr></thead>
          <tbody>
            {tasks.map((t) => (
              <tr key={t.id}>
                <td>{t.original_filename ?? t.id}{t.original_deleted && <> <span className="badge">{pl.tasks.originalDeleted}</span></>}
                  {t.status === 'approved' && !t.original_deleted && t.delete_at && t.delete_at > nowTs && (
                    <div><small>{pl.tasks.retentionLeft}: {fmtCountdown(t.delete_at - nowTs)}</small></div>
                  )}</td>
                <td><span className={`badge ${t.status}`}>{pl.status[t.status] ?? t.status}</span>
                  {t.status === 'failed' && t.error_message && <div>{t.error_message}</div>}</td>
                <td><progress value={t.progress_pct} max={100} aria-label={`${pl.tasks.colProgress}: ${t.original_filename ?? ''}`} /> {t.progress_pct}%</td>
                <td>{fmtTime(t.created_at)}</td>
                <td className="row">
                  {(t.status === 'review' || t.status === 'approved') && <Link to={`/tasks/${t.id}/review`}>{pl.tasks.review}<span className="visually-hidden">: {t.original_filename}</span></Link>}
                  {t.status === 'approved' && !t.original_deleted && (t.delete_at == null || t.delete_at > nowTs) && (
                    <Btn variant="secondary" onPress={() => cloneVersion(t.id)}>{pl.tasks.newVersion}<span className="visually-hidden">: {t.original_filename}</span></Btn>
                  )}
                  <Link to={`/stats?task=${t.id}`}>{pl.tasks.stats}<span className="visually-hidden">: {t.original_filename}</span></Link>
                  {(t.status === 'approved' || t.status === 'failed') && <Btn variant="secondary" onPress={() => del(t.id)}>{pl.tasks.deleteResult}<span className="visually-hidden">: {t.original_filename}</span></Btn>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
