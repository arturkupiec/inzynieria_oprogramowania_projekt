import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Form } from 'react-aria-components';
import { api } from '../api';
import { useAuth } from '../auth';
import { Btn, Field, Msg, SelectField, errText, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';
import type { CreatedUser, Role, User } from '../types';

export const SHORT_RETENTION_S = 300;
const ROLES: Role[] = ['editor', 'restorer', 'admin'];

export function AdminPage() {
  usePageTitle(pl.admin.title);
  const { me } = useAuth();
  const [users, setUsers] = useState<User[]>([]);
  const [login, setLogin] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState<Role>('editor');
  const [errs, setErrs] = useState<Record<string, string>>({});
  const [created, setCreated] = useState<CreatedUser | null>(null);
  const [error, setError] = useState('');
  const [ok, setOk] = useState('');
  const [ret, setRet] = useState('');
  const [retCur, setRetCur] = useState<number | null>(null);
  const [retErr, setRetErr] = useState('');
  const [retOk, setRetOk] = useState('');

  const load = useCallback(() => api.users().then(setUsers).catch((e) => setError(errText(e))), []);
  useEffect(() => {
    load();
    api.getRetention().then((r) => { setRetCur(r.default_retention_s); setRet(String(r.default_retention_s)); }).catch((e) => setError(errText(e)));
  }, [load]);

  async function create(e: FormEvent) {
    e.preventDefault();
    setError(''); setOk(''); setCreated(null);
    const v: Record<string, string> = {};
    if (!login.trim()) v.login = pl.admin.loginInvalid;
    if (password.length < 8) v.password = pl.admin.passwordInvalid;
    setErrs(v);
    if (Object.keys(v).length) return;
    try {
      const u = await api.createUser({ login: login.trim(), password, role });
      setCreated(u); setOk(pl.admin.created); setLogin(''); setPassword(''); load();
    } catch (err) { setError(errText(err)); }
  }

  async function changeRole(u: User, r: Role) {
    setError(''); setOk('');
    try { await api.patchUser(u.id, { role: r }); setOk(pl.admin.roleChanged); load(); } catch (err) { setError(errText(err)); }
  }
  async function unlock(u: User) {
    setError(''); setOk('');
    try { await api.patchUser(u.id, { unlock: true }); setOk(pl.admin.unlocked); load(); } catch (err) { setError(errText(err)); }
  }
  async function del(u: User) {
    if (!window.confirm(pl.admin.deleteConfirm)) return;
    setError(''); setOk('');
    try { await api.deleteUser(u.id); setOk(pl.admin.deleted); load(); } catch (err) { setError(errText(err)); }
  }

  const retNum = Number(ret);
  const retValid = ret.trim() !== '' && Number.isInteger(retNum) && retNum >= 5 && retNum <= 604800;
  const retShort = retValid && retNum < SHORT_RETENTION_S;

  async function saveRet(e: FormEvent) {
    e.preventDefault();
    setRetOk(''); setError('');
    if (!retValid) { setRetErr(pl.admin.retentionInvalid); return; }
    setRetErr('');
    try { await api.setRetention(retNum); setRetCur(retNum); setRetOk(pl.admin.retentionSaved); } catch (err) { setError(errText(err)); }
  }

  const now = Date.now() / 1000;
  return (
    <>
      <h1>{pl.admin.title}</h1>
      <Msg kind="error">{error}</Msg>
      <Msg kind="ok">{ok}</Msg>

      <h2>{pl.admin.users}</h2>
      {created && (
        <section aria-labelledby="totp-h" className="msg warn">
          <h3 id="totp-h">{pl.admin.totpTitle}</h3>
          <p>{pl.admin.totpWarn}</p>
          <dl>
            <dt>{pl.admin.totpSecret}</dt><dd className="mono">{created.totp_secret}</dd>
            <dt>{pl.admin.totpUri}</dt><dd className="mono">{created.otpauth_uri}</dd>
          </dl>
          <Btn variant="secondary" onPress={() => setCreated(null)}>{pl.admin.dismiss}</Btn>
        </section>
      )}
      <table>
        <caption className="visually-hidden">{pl.admin.users}</caption>
        <thead><tr><th scope="col">{pl.admin.colLogin}</th><th scope="col">{pl.admin.colRole}</th><th scope="col">{pl.admin.colActions}</th></tr></thead>
        <tbody>{users.map((u) => (
          <tr key={u.id}>
            <td>{u.login}{u.locked_until && u.locked_until > now ? <> <span className="badge failed">{pl.admin.locked}</span></> : null}</td>
            <td>
              <label className="visually-hidden" htmlFor={`role-${u.id}`}>{pl.admin.changeRole}: {u.login}</label>
              <select id={`role-${u.id}`} value={u.role} onChange={(e) => changeRole(u, e.target.value as Role)} disabled={u.id === me?.id}>
                {ROLES.map((r) => <option key={r} value={r}>{pl.roles[r]}</option>)}
              </select>
            </td>
            <td className="row">
              {u.locked_until && u.locked_until > now ? <Btn variant="secondary" onPress={() => unlock(u)}>{pl.admin.unlock}<span className="visually-hidden">: {u.login}</span></Btn> : null}
              {u.id !== me?.id && <Btn variant="danger" onPress={() => del(u)}>{pl.delete}<span className="visually-hidden">: {u.login}</span></Btn>}
            </td>
          </tr>
        ))}</tbody>
      </table>

      <h3>{pl.admin.createUser}</h3>
      <Form onSubmit={create} validationBehavior="aria">
        <Field label={pl.login.login} value={login} onChange={setLogin} error={errs.login} autoComplete="off" isRequired />
        <Field label={pl.admin.password} type="password" value={password} onChange={setPassword} error={errs.password} autoComplete="new-password" isRequired />
        <SelectField id="new-role" label={pl.admin.role} value={role} onChange={(v) => setRole(v as Role)}>
          {ROLES.map((r) => <option key={r} value={r}>{pl.roles[r]}</option>)}
        </SelectField>
        <Btn type="submit">{pl.admin.createUser}</Btn>
      </Form>

      <h2>{pl.admin.retention}</h2>
      {retCur !== null && <p>{pl.admin.retentionCurrent}: <strong>{retCur} s</strong></p>}
      <Form onSubmit={saveRet} validationBehavior="aria">
        <Field label={pl.admin.retentionLabel} value={ret} onChange={setRet} inputMode="numeric" hint={pl.admin.retentionHelp} error={retErr} />
        <Msg kind="warn">{retShort ? pl.admin.retentionWarn : ''}</Msg>
        <Msg kind="ok">{retOk}</Msg>
        <Btn type="submit">{pl.save}</Btn>
      </Form>
    </>
  );
}
