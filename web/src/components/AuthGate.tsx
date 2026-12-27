import { useState, type FormEvent } from 'react';
import { KeyRound, ShieldCheck, Sun, Moon, AlertCircle } from 'lucide-react';
import { createAuthSession } from '../api/client';

interface AuthGateProps {
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
  onAuthenticated: () => void;
}

export function AuthGate({ theme, onToggleTheme, onAuthenticated }: AuthGateProps) {
  const [token, setToken] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const logoSrc =
    theme === 'dark' ? '/assets/gbench-logo.png' : '/assets/gbench-logo-light.png';

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const clean = token.trim();
    if (!clean) {
      setError('Enter the bootstrap token printed by `gbench-web`.');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const ok = await createAuthSession(clean);
      if (ok) {
        setToken('');
        onAuthenticated();
      } else {
        setError('Authentication failed.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Invalid bootstrap token');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="min-h-screen flex flex-col items-center justify-center px-4 py-12">
      <div className="fixed top-4 right-4 z-30">
        <button
          type="button"
          onClick={onToggleTheme}
          className="panel-surface px-3 py-1.5 rounded text-xs font-medium flex items-center gap-1.5 hover:border-[var(--border-strong)] cursor-pointer"
          aria-label="Toggle color theme"
        >
          {theme === 'dark' ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          <span>{theme === 'dark' ? 'Light Alabaster' : 'Dark Graphite'}</span>
        </button>
      </div>

      <div className="w-full max-w-md panel-surface rounded-md p-6 shadow-sm">
        <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-4 mb-5">
          <div className="flex items-center gap-3 min-w-0">
            <img src={logoSrc} alt="gBench logo" className="h-8 w-auto object-contain shrink-0" />
            <div className="min-w-0">
              <div className="text-sm font-semibold tracking-tight">gBench Workstation</div>
              <div className="text-[11px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                Loopback Session Gate
              </div>
            </div>
          </div>
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] shrink-0">
            <ShieldCheck className="w-3 h-3" />
            127.0.0.1
          </span>
        </div>

        <p className="text-xs leading-relaxed text-[var(--ink-secondary)] mb-4">
          Paste the one-time bootstrap auth token printed to stdout when{' '}
          <code className="px-1 py-0.5 rounded panel-inset text-[var(--ink-primary)]">
            gbench-web
          </code>{' '}
          started. The session exchanges it for an <code className="text-[var(--ink-primary)]">HttpOnly</code>{' '}
          cookie and an in-memory CSRF token (never persisted to browser storage).
        </p>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label
              htmlFor="bootstrap-token"
              className="block text-[11px] font-mono uppercase tracking-wider text-[var(--ink-secondary)] mb-1.5"
            >
              Bootstrap Auth Token
            </label>
            <div className="relative">
              <KeyRound className="w-4 h-4 text-[var(--ink-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                id="bootstrap-token"
                type="password"
                autoComplete="off"
                spellCheck={false}
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="Paste token from gbench-web terminal..."
                className="input-instrument w-full pl-9 pr-3 py-2 rounded text-xs font-mono"
              />
            </div>
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded p-2.5 text-xs bg-[var(--crimson-soft)] text-[var(--crimson)] border border-[var(--crimson)]/30">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full py-2 px-4 rounded text-xs font-semibold tracking-wide bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-50 transition-colors cursor-pointer"
          >
            {submitting ? 'Establishing Session…' : 'Unlock Workstation'}
          </button>
        </form>
      </div>
    </div>
  );
}
