import { Link, Navigate, Route, Routes } from 'react-router-dom';
import { useAuth } from './auth';
import { Layout } from './components/Layout';
import { usePageTitle } from './components/ui';
import { pl } from './i18n/pl';
import type { Role } from './types';
import { LoginPage } from './pages/LoginPage';
import { TasksPage } from './pages/TasksPage';
import { ReviewPage } from './pages/ReviewPage';
import { LivePage } from './pages/LivePage';
import { ReportersPage } from './pages/ReportersPage';
import { AdminPage } from './pages/AdminPage';
import { RestorePage } from './pages/RestorePage';
import { AuditPage } from './pages/AuditPage';
import { StatsPage } from './pages/StatsPage';

const HOME: Record<Role, string> = { editor: '/tasks', admin: '/admin', restorer: '/restore' };

function Guard({ roles, children }: { roles: Role[]; children: JSX.Element }) {
  const { me, loading } = useAuth();
  if (loading) return <p role="status">{pl.loading}</p>;
  if (!me) return <Navigate to="/login" replace />;
  if (!roles.includes(me.role)) return <Navigate to={HOME[me.role]} replace />;
  return children;
}

function Home() {
  const { me, loading } = useAuth();
  if (loading) return <p role="status">{pl.loading}</p>;
  return <Navigate to={me ? HOME[me.role] : '/login'} replace />;
}

function NotFound() {
  usePageTitle(pl.notFound.title);
  return (<><h1>{pl.notFound.title}</h1><p><Link to="/">{pl.notFound.back}</Link></p></>);
}

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Home />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/tasks" element={<Guard roles={['editor']}><TasksPage /></Guard>} />
        <Route path="/tasks/:id/review" element={<Guard roles={['editor']}><ReviewPage /></Guard>} />
        <Route path="/live" element={<Guard roles={['editor']}><LivePage /></Guard>} />
        <Route path="/reporters" element={<Guard roles={['admin']}><ReportersPage /></Guard>} />
        <Route path="/admin" element={<Guard roles={['admin']}><AdminPage /></Guard>} />
        <Route path="/restore" element={<Guard roles={['restorer']}><RestorePage /></Guard>} />
        <Route path="/audit" element={<Guard roles={['admin', 'restorer']}><AuditPage /></Guard>} />
        <Route path="/stats" element={<Guard roles={['editor', 'admin']}><StatsPage /></Guard>} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
