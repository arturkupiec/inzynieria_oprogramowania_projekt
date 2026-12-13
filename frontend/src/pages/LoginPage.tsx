import { useState, type FormEvent } from 'react';
import { Navigate, useNavigate } from 'react-router-dom';
import { Form } from 'react-aria-components';
import { ApiError } from '../api';
import { useAuth } from '../auth';
import { Btn, Field, Msg, usePageTitle } from '../components/ui';
import { pl } from '../i18n/pl';

export function LoginPage() {
  usePageTitle(pl.login.title);
  const { me, signIn } = useAuth();
  const nav = useNavigate();
  const [login, setLogin] = useState('');
  const [password, setPassword] = useState('');
  const [totp, setTotp] = useState('');
  const [errs, setErrs] = useState<{ login?: string; password?: string; totp?: string }>({});
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  if (me) return <Navigate to="/" replace />;

  async function submit(e: FormEvent) {
    e.preventDefault();
    const v = {
      login: login.trim() ? undefined : pl.login.required,
      password: password ? undefined : pl.login.required,
      totp: /^[0-9]{6}$/.test(totp) ? undefined : pl.login.totpInvalid,
    };
    setErrs(v);
    setError('');
    if (v.login || v.password || v.totp) return;
    setBusy(true);
    try {
      await signIn(login.trim(), password, totp);
      nav('/', { replace: true });
    } catch (err) {
      const st = err instanceof ApiError ? err.status : 0;
      setError(st === 423 ? pl.login.locked : st === 401 ? pl.login.invalid : (err as Error).message);
      setTotp('');
    } finally { setBusy(false); }
  }

  return (
    <>
      <h1>{pl.login.title}</h1>
      <Form onSubmit={submit} validationBehavior="aria">
        <Field label={pl.login.login} value={login} onChange={setLogin} autoComplete="username" error={errs.login} isRequired />
        <Field label={pl.login.password} type="password" value={password} onChange={setPassword} autoComplete="current-password" error={errs.password} isRequired />
        <Field label={pl.login.totp} value={totp} onChange={setTotp} inputMode="numeric" maxLength={6} autoComplete="one-time-code"
          hint={pl.login.totpHint} error={errs.totp} isRequired />
        <Msg kind="error">{error}</Msg>
        <Btn type="submit" isDisabled={busy}>{pl.login.submit}</Btn>
      </Form>
      <p>{pl.login.sessionHint}</p>
    </>
  );
}
