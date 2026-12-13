import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Form } from 'react-aria-components';
import { api } from '../api';
import { Btn, Check, Field, Msg, SelectField, errText, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { LiveSession, LiveStatus, Reporter } from '../types';

function Session({ s, onStop }: { s: LiveSession; onStop: () => void }) {
  const [st, setSt] = useState<LiveStatus | null>(null);
  const [err, setErr] = useState('');
  useEffect(() => {
    let alive = true;
    const tick = () => api.liveStatus(s.task_id).then((r) => alive && (setSt(r), setErr(''))).catch((e) => alive && setErr(errText(e)));
    tick();
    const t = setInterval(tick, 2000);
    return () => { alive = false; clearInterval(t); };
  }, [s.task_id]);
  return (
    <section aria-labelledby={`live-${s.task_id}`}>
      <h3 id={`live-${s.task_id}`}>{pl.live.outputUrl}</h3>
      <p><code className="mono" data-testid="output-url">{s.output_rtsp_url}</code></p>
      <h3>{pl.live.telemetry}</h3>
      <Msg kind="error">{err}</Msg>
      <div role="alert" className={st?.failsafe_active ? 'msg error' : undefined}>{st?.failsafe_active ? pl.live.failsafe : ''}</div>
      <dl className="telemetry" aria-live="off">
        <div><dt>{pl.live.latency}</dt><dd>{st ? `${Math.round(st.latency_ms)} ${pl.live.ms}` : '—'}</dd></div>
        <div><dt>{pl.live.fps}</dt><dd>{st ? st.fps.toFixed(1) : '—'}</dd></div>
        <div><dt>{pl.live.buffer}</dt><dd>{st ? `${st.buffer_fill_s.toFixed(1)} ${pl.live.sec}` : '—'}</dd></div>
      </dl>
      <p><Btn variant="danger" onPress={onStop}>{pl.live.stop}</Btn></p>
    </section>
  );
}

export function LivePage() {
  usePageTitle(pl.live.title);
  const [sessions, setSessions] = useState<LiveSession[]>([]);
  const [reporters, setReporters] = useState<Reporter[]>([]);
  const [url, setUrl] = useState('');
  const [urlErr, setUrlErr] = useState('');
  const [face, setFace] = useState(true);
  const [txt, setTxt] = useState(true);
  const [voice, setVoice] = useState(true);
  const [reporter, setReporter] = useState('');
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');

  const load = useCallback(() => api.live().then((l) => setSessions(l.filter((x) => !x.status || ['starting', 'running', 'queued', 'processing', 'active'].includes(x.status) || true))).catch((e) => setError(errText(e))), []);
  useEffect(() => { load(); api.reporters().then(setReporters).catch(() => undefined); }, [load]);

  async function start(e: FormEvent) {
    e.preventDefault();
    setError(''); setOk('');
    if (!/^rtsps?:\/\/\S+/i.test(url.trim())) { setUrlErr(pl.live.sourceInvalid); return; }
    setUrlErr('');
    if (!face && !txt && !voice) { setError(pl.tasks.noScopeError); return; }
    try {
      const s = await api.liveStart({ source_url: url.trim(), scope_face: face, scope_txt: txt, scope_voice: voice, reporter_id: reporter || null });
      setSessions((prev) => [s, ...prev.filter((p) => p.task_id !== s.task_id)]);
      setOk(pl.live.started);
    } catch (err) { setError(errText(err)); }
  }
  async function stop(id: string) {
    setError(''); setOk('');
    try { await api.liveStop(id); setSessions((p) => p.filter((s) => s.task_id !== id)); setOk(pl.live.stopped); } catch (err) { setError(errText(err)); }
  }

  return (
    <>
      <h1>{pl.live.title}</h1>
      <Form onSubmit={start} validationBehavior="aria">
        <Field label={pl.live.sourceUrl} value={url} onChange={setUrl} error={urlErr} type="url" isRequired />
        <fieldset>
          <legend>{pl.tasks.scope}</legend>
          <Check isSelected={face} onChange={setFace}>{pl.tasks.face}</Check>
          <Check isSelected={txt} onChange={setTxt}>{pl.tasks.txt}</Check>
          <Check isSelected={voice} onChange={setVoice}>{pl.tasks.voice}</Check>
        </fieldset>
        <SelectField id="live-reporter" label={pl.tasks.reporter} value={reporter} onChange={setReporter}>
          <option value="">{pl.tasks.noReporter}</option>
          {reporters.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </SelectField>
        <Btn type="submit">{pl.live.start}</Btn>
      </Form>
      <Msg kind="error">{error}</Msg>
      <Msg kind="ok">{ok}</Msg>
      <h2>{pl.live.sessions}</h2>
      {sessions.length === 0 ? <p>{pl.live.noSessions}</p> : sessions.map((s) => <Session key={s.task_id} s={s} onStop={() => stop(s.task_id)} />)}
    </>
  );
}
