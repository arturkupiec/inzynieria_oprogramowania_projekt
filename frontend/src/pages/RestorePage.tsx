import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Form } from 'react-aria-components';
import { api, ApiError, saveBlob } from '../api';
import { Btn, Field, Msg, errText, fmtTime, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { RestoreTask } from '../types';

export function RestorePage() {
  usePageTitle(pl.restore.title);
  const [items, setItems] = useState<RestoreTask[]>([]);
  const [sel, setSel] = useState<RestoreTask | null>(null);
  const [pwd, setPwd] = useState('');
  const [totp, setTotp] = useState('');
  const [errs, setErrs] = useState<Record<string, string>>({});
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => api.restoreTasks().then(setItems).catch((e) => setError(errText(e))), []);
  useEffect(() => { load(); }, [load]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!sel) return;
    setError(''); setOk('');
    const v: Record<string, string> = {};
    if (!pwd) v.pwd = pl.restore.required;
    if (!/^[0-9]{6}$/.test(totp)) v.totp = pl.restore.totpInvalid;
    setErrs(v);
    if (Object.keys(v).length) return;
    setBusy(true);
    try {
      const res = await api.restore(sel.task_id, pwd, totp);
      const sha = res.headers.get('X-Content-SHA256');
      await saveBlob(res, sel.original_filename ?? 'oryginal');
      setOk(pl.restore.done + (sha ? ` ${pl.restore.sha}: ${sha}` : ''));
      setPwd(''); setTotp('');
    } catch (err) {
      const st = err instanceof ApiError ? err.status : 0;
      setError(st === 403 ? pl.restore.denied : st === 410 ? pl.restore.expired : errText(err));
      setTotp('');
      if (st === 410) load();
    } finally { setBusy(false); }
  }

  return (
    <>
      <h1>{pl.restore.title}</h1>
      <h2>{pl.restore.list}</h2>
      {items.length === 0 ? <p>{pl.restore.empty}</p> : (
        <table>
          <caption className="visually-hidden">{pl.restore.list}</caption>
          <thead><tr><th scope="col">{pl.restore.colFile}</th><th scope="col">{pl.restore.colDeleteAt}</th><th scope="col">{pl.restore.colActions}</th></tr></thead>
          <tbody>{items.map((t) => (
            <tr key={t.task_id}>
              <td>{t.original_filename ?? t.task_id}</td><td>{fmtTime(t.delete_at)}</td>
              <td><Btn variant="secondary" onPress={() => { setSel(t); setOk(''); setError(''); }}>{pl.restore.choose}<span className="visually-hidden">: {t.original_filename}</span></Btn></td>
            </tr>
          ))}</tbody>
        </table>
      )}
      {sel && (
        <section aria-labelledby="rf">
          <h2 id="rf">{pl.restore.formTitle}: {sel.original_filename}</h2>
          <Form onSubmit={submit} validationBehavior="aria">
            <Field label={pl.restore.keyPassword} type="password" value={pwd} onChange={setPwd} error={errs.pwd} autoComplete="off" isRequired />
            <Field label={pl.restore.totp} value={totp} onChange={setTotp} inputMode="numeric" maxLength={6} autoComplete="one-time-code" error={errs.totp} isRequired />
            <Msg kind="error">{error}</Msg>
            <Msg kind="ok">{ok}</Msg>
            <Btn type="submit" isDisabled={busy}>{pl.restore.submit}</Btn>
          </Form>
        </section>
      )}
      {!sel && <><Msg kind="error">{error}</Msg><Msg kind="ok">{ok}</Msg></>}
    </>
  );
}
