import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { api } from '../api';
import { Btn, Field, Msg, SelectField, errText, fmtTime, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { AuditEvent } from '../types';

const LIMIT = 50;
const toTs = (v: string) => (v ? Math.floor(new Date(v).getTime() / 1000) : undefined);

export function AuditPage() {
  usePageTitle(pl.audit.title);
  const [action, setAction] = useState('');
  const [userId, setUserId] = useState('');
  const [taskId, setTaskId] = useState('');
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');
  const [applied, setApplied] = useState({ action: '', userId: '', taskId: '', from: '', to: '' });
  const [offset, setOffset] = useState(0);
  const [items, setItems] = useState<AuditEvent[]>([]);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState('');

  const load = useCallback(() => {
    api.audit({
      action: applied.action, user_id: applied.userId.trim(), task_id: applied.taskId.trim(),
      from_ts: toTs(applied.from), to_ts: toTs(applied.to), limit: LIMIT, offset,
    }).then((r) => { setItems(r.items); setTotal(r.total); setError(''); }).catch((e) => setError(errText(e)));
  }, [applied, offset]);
  useEffect(() => { load(); }, [load]);

  function submit(e: FormEvent) {
    e.preventDefault();
    setOffset(0);
    setApplied({ action, userId, taskId, from, to });
  }
  function reset() {
    setAction(''); setUserId(''); setTaskId(''); setFrom(''); setTo(''); setOffset(0);
    setApplied({ action: '', userId: '', taskId: '', from: '', to: '' });
  }

  return (
    <>
      <h1>{pl.audit.title}</h1>
      <p>{pl.audit.readonly}</p>
      <h2>{pl.audit.filters}</h2>
      <form onSubmit={submit}>
        <SelectField id="f-action" label={pl.audit.action} value={action} onChange={setAction}>
          <option value="">{pl.audit.allActions}</option>
          {Object.entries(pl.audit.actions).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </SelectField>
        <Field label={pl.audit.userId} value={userId} onChange={setUserId} />
        <Field label={pl.audit.taskId} value={taskId} onChange={setTaskId} />
        <Field label={pl.audit.from} type="datetime-local" value={from} onChange={setFrom} />
        <Field label={pl.audit.to} type="datetime-local" value={to} onChange={setTo} />
        <div className="row"><Btn type="submit">{pl.audit.apply}</Btn><Btn variant="secondary" onPress={reset}>{pl.audit.reset}</Btn></div>
      </form>
      <Msg kind="error">{error}</Msg>
      {items.length === 0 ? <p role="status">{pl.audit.empty}</p> : (
        <table>
          <caption className="visually-hidden">{pl.audit.title}</caption>
          <thead><tr>
            <th scope="col">{pl.audit.colTime}</th><th scope="col">{pl.audit.colAction}</th><th scope="col">{pl.audit.colUser}</th>
            <th scope="col">{pl.audit.colTask}</th><th scope="col">{pl.audit.colIp}</th><th scope="col">{pl.audit.colDetails}</th>
          </tr></thead>
          <tbody>{items.map((a) => (
            <tr key={a.id}>
              <td>{fmtTime(a.timestamp)}</td><td>{pl.audit.actions[a.action] ?? a.action}</td>
              <td>{a.user_login ?? a.user_id ?? '—'}</td><td className="mono">{a.task_id ?? '—'}</td><td>{a.ip}</td>
              <td className="mono">{a.details ? JSON.stringify(a.details) : '—'}</td>
            </tr>
          ))}</tbody>
        </table>
      )}
      <div className="row">
        <Btn variant="secondary" isDisabled={offset === 0} onPress={() => setOffset(Math.max(0, offset - LIMIT))}>{pl.audit.prev}</Btn>
        <span>{pl.audit.page} {Math.floor(offset / LIMIT) + 1} / {Math.max(1, Math.ceil(total / LIMIT))}</span>
        <Btn variant="secondary" isDisabled={offset + LIMIT >= total} onPress={() => setOffset(offset + LIMIT)}>{pl.audit.next}</Btn>
      </div>
    </>
  );
}
