import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Form } from 'react-aria-components';
import { api } from '../api';
import { Btn, Field, Msg, errText, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { Reporter } from '../types';

export function ReportersPage() {
  usePageTitle(pl.reporters.title);
  const [items, setItems] = useState<Reporter[]>([]);
  const [name, setName] = useState('');
  const [consent, setConsent] = useState('');
  const [photos, setPhotos] = useState<File[]>([]);
  const [voice, setVoice] = useState<File | null>(null);
  const [errs, setErrs] = useState<Record<string, string>>({});
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => api.reporters().then(setItems).catch((e) => setError(errText(e))), []);
  useEffect(() => { load(); }, [load]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(''); setOk('');
    const today = new Date().toISOString().slice(0, 10);
    const v: Record<string, string> = {};
    if (!name.trim()) v.name = pl.reporters.nameInvalid;
    if (!consent || consent > today) v.consent = pl.reporters.consentInvalid;
    if (photos.length < 3 || photos.length > 10) v.photos = pl.reporters.photosInvalid;
    if (!voice) v.voice = pl.reporters.voiceInvalid;
    setErrs(v);
    if (Object.keys(v).length) return;
    const fd = new FormData();
    fd.append('name', name.trim());
    fd.append('consent_at', String(Math.floor(new Date(consent + 'T00:00:00Z').getTime() / 1000)));
    photos.forEach((p) => fd.append('photos', p));
    fd.append('voice_sample', voice!);
    setBusy(true);
    try {
      await api.createReporter(fd);
      setOk(pl.reporters.created); setName(''); setConsent(''); setPhotos([]); setVoice(null);
      (e.target as HTMLFormElement).reset();
      load();
    } catch (err) { setError(errText(err)); } finally { setBusy(false); }
  }

  async function del(r: Reporter) {
    if (!window.confirm(pl.reporters.deleteConfirm)) return;
    try { await api.deleteReporter(r.id); setOk(pl.reporters.deleted); load(); } catch (err) { setError(errText(err)); }
  }

  return (
    <>
      <h1>{pl.reporters.title}</h1>
      <h2>{pl.reporters.create}</h2>
      <Form onSubmit={submit} validationBehavior="aria">
        <Field label={pl.reporters.name} value={name} onChange={setName} error={errs.name} isRequired />
        <Field label={pl.reporters.consent} type="date" value={consent} onChange={setConsent} hint={pl.reporters.consentNote} error={errs.consent} isRequired />
        <div className="field">
          <label htmlFor="photos">{pl.reporters.photos}</label>
          <input id="photos" type="file" accept="image/jpeg,image/png" multiple aria-invalid={!!errs.photos} aria-describedby={errs.photos ? 'photos-err' : undefined}
            onChange={(e) => setPhotos(Array.from(e.target.files ?? []))} />
          {errs.photos && <span id="photos-err" className="field-error">{errs.photos}</span>}
        </div>
        <div className="field">
          <label htmlFor="voice">{pl.reporters.voice}</label>
          <input id="voice" type="file" accept="audio/*" aria-invalid={!!errs.voice} aria-describedby={errs.voice ? 'voice-err' : undefined}
            onChange={(e) => setVoice(e.target.files?.[0] ?? null)} />
          {errs.voice && <span id="voice-err" className="field-error">{errs.voice}</span>}
        </div>
        <Msg kind="error">{error}</Msg>
        <Msg kind="ok">{ok}</Msg>
        <Btn type="submit" isDisabled={busy}>{pl.reporters.create}</Btn>
      </Form>

      <h2>{pl.reporters.list}</h2>
      {items.length === 0 ? <p>{pl.reporters.empty}</p> : (
        <table>
          <caption className="visually-hidden">{pl.reporters.list}</caption>
          <thead><tr>
            <th scope="col">{pl.reporters.colName}</th><th scope="col">{pl.reporters.colPhotos}</th>
            <th scope="col">{pl.reporters.colVoice}</th><th scope="col">{pl.reporters.colConsent}</th><th scope="col">{pl.admin.colActions}</th>
          </tr></thead>
          <tbody>{items.map((r) => (
            <tr key={r.id}>
              <td>{r.name}</td><td>{r.photo_count}</td><td>{Math.round(r.voice_duration_s)}</td>
              <td>{new Date(r.consent_at * 1000).toLocaleDateString('pl-PL')}</td>
              <td><Btn variant="danger" onPress={() => del(r)}>{pl.delete}<span className="visually-hidden">: {r.name}</span></Btn></td>
            </tr>
          ))}</tbody>
        </table>
      )}
    </>
  );
}
