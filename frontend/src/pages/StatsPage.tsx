import { useEffect, useState, type FormEvent } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api, saveBlob } from '../api';
import { useAuth } from '../auth';
import { Btn, Field, Msg, SelectField, errText, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { Task, TaskStats } from '../types';

const SINGLE_KEYS = ['faces', 'plates', 'texts', 'words_removed', 'frames', 'fps', 'rtf', 'bytes_in', 'duration_s'] as const;
const GLOBAL_LABELS: Record<string, string> = {
  tasks_count: 'Liczba zadań', file_tasks: 'Zadania plikowe', live_tasks: 'Transmisje na żywo',
  total_duration_s: 'Łączny czas trwania (s)', total_bytes_in: 'Łączny rozmiar wejściowy (bajty)',
  total_words_removed: 'Usunięte słowa', total_faces: 'Twarze', total_plates: 'Tablice', total_texts: 'Teksty',
  total_frames: 'Klatki', avg_fps: 'Średnia liczba klatek na sekundę', avg_rtf: 'Średni RTF', total_processing_s: 'Łączny czas przetwarzania (s)',
};
const dayStart = (d: string) => (d ? Math.floor(new Date(d + 'T00:00:00').getTime() / 1000) : undefined);
const dayEnd = (d: string) => (d ? Math.floor(new Date(d + 'T23:59:59').getTime() / 1000) : undefined);

export function StatsPage() {
  usePageTitle(pl.stats.title);
  const { me } = useAuth();
  const [params] = useSearchParams();
  const [tasks, setTasks] = useState<Task[]>([]);
  const [taskId, setTaskId] = useState(params.get('task') ?? '');
  const [single, setSingle] = useState<TaskStats | null>(null);
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');
  const [glob, setGlob] = useState<Record<string, number> | null>(null);
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');
  const [rangeErr, setRangeErr] = useState('');

  useEffect(() => { if (me?.role === 'editor') api.tasks().then(setTasks).catch((e) => setError(errText(e))); }, [me]);
  useEffect(() => {
    if (!taskId) { setSingle(null); return; }
    api.taskStats(taskId).then((s) => { setSingle(s); setError(''); }).catch((e) => { setSingle(null); setError(errText(e)); });
  }, [taskId]);

  function range(): { from_ts?: number; to_ts?: number } | null {
    if (from && to && from > to) { setRangeErr(pl.stats.invalidRange); return null; }
    setRangeErr('');
    return { from_ts: dayStart(from), to_ts: dayEnd(to) };
  }
  async function showGlobal(e: FormEvent) {
    e.preventDefault(); setOk(''); setError('');
    const r = range(); if (!r) return;
    try { setGlob(await api.globalStats(r)); } catch (err) { setError(errText(err)); }
  }
  async function exportCsv() {
    setOk(''); setError('');
    const r = range(); if (!r) return;
    try { await saveBlob(await api.exportCsv(r), 'statystyki.csv'); setOk(pl.stats.exported); } catch (err) { setError(errText(err)); }
  }

  return (
    <>
      <h1>{pl.stats.title}</h1>
      <Msg kind="error">{error}</Msg>
      <Msg kind="ok">{ok}</Msg>

      {me?.role === 'editor' && (
        <section aria-labelledby="st-single">
          <h2 id="st-single">{pl.stats.single}</h2>
          <SelectField id="st-task" label={pl.stats.taskSelect} value={taskId} onChange={setTaskId}>
            <option value="">{pl.stats.chooseTask}</option>
            {tasks.map((t) => <option key={t.id} value={t.id}>{t.original_filename ?? t.id}</option>)}
          </SelectField>
          {tasks.length === 0 && <p>{pl.stats.noTasks}</p>}
          {single && (
            <table>
              <caption className="visually-hidden">{pl.stats.single}</caption>
              <thead><tr><th scope="col">{pl.stats.metric}</th><th scope="col">{pl.stats.value}</th></tr></thead>
              <tbody>{SINGLE_KEYS.map((k) => <tr key={k}><th scope="row">{pl.stats[k]}</th><td>{String(single[k])}</td></tr>)}</tbody>
            </table>
          )}
        </section>
      )}

      <section aria-labelledby="st-global">
        <h2 id="st-global">{pl.stats.global}</h2>
        <form onSubmit={showGlobal}>
          <Field label={pl.stats.from} type="date" value={from} onChange={setFrom} />
          <Field label={pl.stats.to} type="date" value={to} onChange={setTo} error={rangeErr} />
          <div className="row">
            <Btn type="submit">{pl.stats.show}</Btn>
            <Btn variant="secondary" onPress={exportCsv}>{pl.stats.export}</Btn>
          </div>
        </form>
        {glob && (
          <table>
            <caption className="visually-hidden">{pl.stats.global}</caption>
            <thead><tr><th scope="col">{pl.stats.metric}</th><th scope="col">{pl.stats.value}</th></tr></thead>
            <tbody>{Object.entries(glob).filter(([k]) => GLOBAL_LABELS[k]).map(([k, v]) => (
              <tr key={k}><th scope="row">{GLOBAL_LABELS[k]}</th><td>{typeof v === 'number' ? Math.round(v * 100) / 100 : String(v)}</td></tr>
            ))}</tbody>
          </table>
        )}
      </section>
    </>
  );
}
