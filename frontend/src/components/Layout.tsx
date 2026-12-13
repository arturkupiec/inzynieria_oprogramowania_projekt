import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { pl } from '../i18n/pl';
import { useAuth } from '../auth';
import { Btn } from './ui';
import type { Role } from '../types';

export const NAV: { to: string; label: string; roles: Role[] }[] = [
  { to: '/tasks', label: pl.nav.tasks, roles: ['editor'] },
  { to: '/live', label: pl.nav.live, roles: ['editor'] },
  { to: '/stats', label: pl.nav.stats, roles: ['editor', 'admin'] },
  { to: '/reporters', label: pl.nav.reporters, roles: ['admin'] },
  { to: '/admin', label: pl.nav.admin, roles: ['admin'] },
  { to: '/restore', label: pl.nav.restore, roles: ['restorer'] },
  { to: '/audit', label: pl.nav.audit, roles: ['admin', 'restorer'] },
];

export function Layout() {
  const { me, signOut } = useAuth();
  const nav = useNavigate();
  return (
    <>
      <a className="skip-link" href="#main">{pl.skipLink}</a>
      <header className="app-header">
        <div className="brand">{pl.appName} <span>· {pl.appSubtitle}</span></div>
        {me && (
          <>
            <nav className="app-nav" aria-label={pl.nav.label}>
              <ul>
                {NAV.filter((n) => n.roles.includes(me.role)).map((n) => (
                  <li key={n.to}><NavLink to={n.to}>{n.label}</NavLink></li>
                ))}
              </ul>
            </nav>
            <div className="user-box">
              <span>{pl.nav.loggedAs}: <strong>{me.login}</strong> ({pl.roles[me.role]})</span>
              <Btn variant="secondary" onPress={async () => { await signOut(); nav('/login'); }}>{pl.nav.logout}</Btn>
            </div>
          </>
        )}
      </header>
      <main id="main" tabIndex={-1}><Outlet /></main>
    </>
  );
}
