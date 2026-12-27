import type { ReactNode } from 'react';
import {
  Activity,
  BarChart3,
  Cloud,
  Cpu,
  GitCompare,
  Lock,
  Moon,
  Pause,
  Play,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import type {
  CapabilitiesResponse,
  HardwareResponse,
  JobSummary,
} from '../types/gbench';

export type NavRoute = 'submit' | 'queue' | 'runs' | 'run-detail' | 'compare';

interface LayoutProps {
  route: NavRoute;
  onNavigate: (route: NavRoute) => void;
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
  onLogout: () => void;
  capabilities?: CapabilitiesResponse | null;
  hardwareData: HardwareResponse | null;
  jobs: JobSummary[];
  children: ReactNode;
}

export function Layout({
  route,
  onNavigate,
  theme,
  onToggleTheme,
  onLogout,
  capabilities,
  hardwareData,
  jobs,
  children,
}: LayoutProps) {
  const logoSrc =
    theme === 'dark' ? '/assets/gbench-logo.png' : '/assets/gbench-logo-light.png';

  const runningCount = jobs.filter((j) => j.status === 'running').length;
  const queuedCount = jobs.filter((j) => j.status === 'queued').length;
  const hw = hardwareData?.hardware;
  const gcs = hardwareData?.gcs;
  const paused = hardwareData?.paused ?? false;
  const quota = capabilities?.quota ?? null;
  const principal = capabilities?.principal ?? null;
  const remoteOnly = Boolean(capabilities?.features?.remote_only);
  const managedCompute =
    Boolean(capabilities?.features?.managed_compute) && !remoteOnly;
  const localServing = capabilities?.features?.local_serving;
  const isRemoteOnlyDisplay =
    Boolean(hw) &&
    hw!.gpus === 0 &&
    (remoteOnly || (localServing === false && !managedCompute));
  const externalBadges = (principal?.badges ?? []).filter((b) => b !== 'local');
  const isExternalAuth = Boolean(capabilities && capabilities.auth_mode !== 'local_token');
  const principalLabel = principal?.display_name || principal?.id || null;
  const quotaText = quota
    ? quota.unlimited
      ? 'Credits: Unlimited'
      : `Credits: ${quota.remaining ?? '—'}${quota.limit != null ? `/${quota.limit}` : ''}`
    : null;

  const navItems: Array<{
    id: NavRoute;
    label: string;
    icon: typeof SlidersHorizontal;
    badge?: string;
  }> = [
    { id: 'submit', label: 'Composer', icon: SlidersHorizontal },
    {
      id: 'queue',
      label: 'Queue & Telemetry',
      icon: Activity,
      badge:
        runningCount + queuedCount > 0 ? `${runningCount}/${queuedCount}` : undefined,
    },
    { id: 'runs', label: 'Results Explorer', icon: BarChart3 },
    { id: 'compare', label: 'Compare', icon: GitCompare },
  ];

  const isNavActive = (id: NavRoute) =>
    route === id || (id === 'runs' && route === 'run-detail');

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-30 h-14 panel-surface border-t-0 border-x-0 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-6 min-w-0">
          <button
            type="button"
            onClick={() => onNavigate('submit')}
            className="flex items-center gap-2.5 shrink-0 cursor-pointer"
          >
            <img src={logoSrc} alt="gBench" className="h-7 w-auto object-contain" />
            <div className="hidden sm:flex flex-col items-start leading-none">
              <span className="text-sm font-semibold tracking-tight">gBench</span>
              <span className="text-[10px] font-mono uppercase tracking-widest text-[var(--ink-secondary)]">
                Instrumentation
              </span>
            </div>
          </button>

          <nav className="flex items-center gap-1 min-w-0 overflow-x-auto" aria-label="Primary">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = isNavActive(item.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onNavigate(item.id)}
                  className={`px-3 py-1.5 rounded text-xs font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                    active
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                      : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-elevated)] border border-transparent'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{item.label}</span>
                  {item.badge && (
                    <span className="ml-0.5 px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--bg-elevated)] text-[var(--ink-primary)] border border-[var(--border-hairline)]">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {hw && (
            <div
              className="hidden xl:flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono panel-inset border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
              title={`${hw.cpu_cores} CPU cores · ${hw.ram_available_gb}/${hw.ram_total_gb} GB RAM`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--ink-muted)] shrink-0" />
              <Cpu className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
              <span className="text-[var(--ink-primary)]">
                {isRemoteOnlyDisplay
                  ? 'Remote-only mode'
                  : hw.gpus === 0 && managedCompute
                    ? 'Managed GPUs'
                    : `${hw.gpus_idle}/${hw.gpus} GPUs idle`}
              </span>
              {!isRemoteOnlyDisplay && hw.gpu_total_vram_gb > 0 && (
                <span>
                  · {hw.gpu_idle_free_vram_gb ?? hw.gpu_free_vram_gb}G free
                </span>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={() => onNavigate('queue')}
            className="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono panel-inset border border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] transition-colors cursor-pointer"
            title="Queue intake state"
          >
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                paused ? 'bg-[var(--amber)]' : 'bg-[var(--emerald)]'
              }`}
            />
            {paused ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{paused ? 'PAUSED' : 'ACTIVE'}</span>
          </button>

          {gcs && (
            <div
              className="hidden 2xl:flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono panel-inset border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
              title={
                gcs.configured
                  ? `Private GCS: gs://${gcs.bucket}/${gcs.prefix}`
                  : 'GCS bucket not configured (local results only)'
              }
            >
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  gcs.configured && gcs.available
                    ? 'bg-[var(--emerald)]'
                    : gcs.configured
                      ? 'bg-[var(--amber)]'
                      : 'bg-[var(--ink-muted)]'
                }`}
              />
              <Cloud className="w-3 h-3 shrink-0" />
              <span className="max-w-[160px] truncate">
                {gcs.configured ? `gs://${gcs.bucket}` : 'Local Only'}
              </span>
            </div>
          )}

          {quotaText && (
            <div
              className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono panel-inset border border-[var(--border-hairline)] text-[var(--ink-secondary)]"
              title={`${quota?.label ?? 'Quota'} (${quota?.unit ?? 'credits'})`}
            >
              <span className="text-[var(--ink-primary)] tabular-nums">
                {quotaText}
              </span>
            </div>
          )}

          {(isExternalAuth || externalBadges.length > 0) && principalLabel && (
            <div className="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono panel-inset border border-[var(--border-hairline)] text-[var(--ink-secondary)]">
              <span className="text-[var(--ink-primary)] truncate max-w-[140px]">
                {principalLabel}
              </span>
              {externalBadges.map((badge) => (
                <span
                  key={badge}
                  className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--bg-elevated)] text-[var(--ink-secondary)] border border-[var(--border-hairline)]"
                >
                  {badge}
                </span>
              ))}
            </div>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            className="p-1.5 rounded panel-elevated hover:border-[var(--border-strong)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
            title={theme === 'dark' ? 'Switch to Light Alabaster' : 'Switch to Dark Graphite'}
            aria-label="Toggle color theme"
          >
            {theme === 'dark' ? (
              <Sun className="w-3.5 h-3.5" />
            ) : (
              <Moon className="w-3.5 h-3.5" />
            )}
          </button>

          {!isExternalAuth && (
            <button
              type="button"
              onClick={onLogout}
              className="px-2.5 py-1.5 rounded panel-elevated hover:border-[var(--border-strong)] text-[11px] font-mono text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] flex items-center gap-1 cursor-pointer"
              title="Revoke session cookie and lock workstation"
            >
              <Lock className="w-3 h-3" />
              <span className="hidden sm:inline">Lock</span>
            </button>
          )}
        </div>
      </header>

      <main className="flex-1 w-full max-w-[96rem] mx-auto px-5 py-5">{children}</main>
    </div>
  );
}
