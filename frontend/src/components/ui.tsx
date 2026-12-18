import { useEffect, type ReactNode } from 'react';
import { Button, Checkbox, FieldError, Input, Label, Text, TextField, type ButtonProps } from 'react-aria-components';

export function usePageTitle(title: string) {
  useEffect(() => { document.title = `${title} – ReportersWatch`; }, [title]);
}

/** Region aria-live – zawsze obecny w DOM, aby czytniki ogłaszały zmiany. */
export function Msg({ kind, children }: { kind: 'error' | 'ok' | 'warn'; children?: ReactNode }) {
  return (
    <div className={`msg ${kind}`} role={kind === 'error' ? 'alert' : 'status'} aria-live={kind === 'error' ? 'assertive' : 'polite'}>
      {children}
    </div>
  );
}

export function Btn({ variant, className, ...p }: ButtonProps & { variant?: 'secondary' | 'danger' }) {
  return <Button {...p} className={`btn ${variant ?? ''} ${className ?? ''}`} />;
}

interface FieldProps {
  label: string;
  value: string;
  onChange: (v: string) => void;
  type?: string;
  error?: string;
  hint?: string;
  autoComplete?: string;
  inputMode?: 'numeric' | 'text';
  isRequired?: boolean;
  maxLength?: number;
}
export function Field({ label, value, onChange, type = 'text', error, hint, autoComplete, inputMode, isRequired, maxLength }: FieldProps) {
  return (
    <TextField className="field" value={value} onChange={onChange} type={type} isInvalid={!!error} isRequired={isRequired}
      autoComplete={autoComplete} inputMode={inputMode} maxLength={maxLength} validationBehavior="aria">
      <Label>{label}</Label>
      <Input />
      {hint && <Text slot="description">{hint}</Text>}
      <FieldError>{error}</FieldError>
    </TextField>
  );
}

export function Check({ children, ...p }: { children: ReactNode; isSelected: boolean; onChange: (v: boolean) => void; isDisabled?: boolean }) {
  return (
    <Checkbox {...p} className="check">
      <div className="box" aria-hidden="true">{p.isSelected ? '✓' : ''}</div>
      {children}
    </Checkbox>
  );
}

export function SelectField({ label, value, onChange, children, id }: { label: string; value: string; onChange: (v: string) => void; children: ReactNode; id: string }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>{children}</select>
    </div>
  );
}

export const fmtTime = (ts?: number | null) => (ts ? new Date(ts * 1000).toLocaleString('pl-PL') : '—');
export function fmtCountdown(remainingSeconds: number): string {
  const s = Math.max(0, Math.floor(remainingSeconds));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const pad = (n: number) => String(n).padStart(2, '0');
  return d > 0 ? `${d} d ${pad(h)}:${pad(m)}:${pad(sec)}` : `${pad(h)}:${pad(m)}:${pad(sec)}`;
}
export const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
