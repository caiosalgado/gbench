import { useState, type ReactNode } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Play,
  Terminal,
  Wrench,
  XCircle,
} from 'lucide-react';
import {
  ApiError,
  createJob,
  dryRunJob,
  preflightJob,
} from '../api/client';
import type {
  CapabilitiesResponse,
  CatalogResponse,
  JobSpec,
  JobSummary,
  ProbeResult,
} from '../types/gbench';
import {
  buildCliTokenGroups,
  clientSideSpecWarnings,
  formatCliCommand,
  sanitizeSpecForMode,
  shellQuoteToken,
} from '../utils/cliPreview';
import { FieldHelp } from './FieldHelp';

interface CliPreviewRailProps {
  spec: JobSpec;
  catalog: CatalogResponse | null;
  capabilities?: CapabilitiesResponse | null;
  onEnqueued: (job: JobSummary) => void;
  onOpenRun?: (runId: string) => void;
  onOpenQueue?: () => void;
}

interface DuplicateConflict {
  message: string;
  code: string;
  existingJobId: string | null;
  existingRunId: string | null;
}

function renderTokenGroup(group: string[], keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  group.forEach((tok, idx) => {
    if (idx > 0) {
      nodes.push(<span key={`${keyPrefix}-sp-${idx}`}> </span>);
    }
    if (tok.startsWith('--')) {
      const eqIdx = tok.indexOf('=');
      if (eqIdx > 2) {
        const flag = tok.slice(0, eqIdx);
        const val = shellQuoteToken(tok.slice(eqIdx + 1));
        nodes.push(
          <span key={`${keyPrefix}-t-${idx}`}>
            <span className="text-[var(--cli-flag)]">{flag}</span>
            <span className="text-[var(--ink-muted)]">=</span>
            <span className="text-[var(--cli-value)]">{val}</span>
          </span>,
        );
        return;
      }
      nodes.push(
        <span key={`${keyPrefix}-t-${idx}`} className="text-[var(--cli-flag)]">
          {tok}
        </span>,
      );
      return;
    }
    nodes.push(
      <span key={`${keyPrefix}-t-${idx}`} className="text-[var(--cli-value)]">
        {shellQuoteToken(tok)}
      </span>,
    );
  });
  return nodes;
}

export function CliPreviewRail({
  spec,
  catalog,
  capabilities,
  onEnqueued,
  onOpenRun,
  onOpenQueue,
}: CliPreviewRailProps) {
  const [priority, setPriority] = useState(0);
  const [priorityDraft, setPriorityDraft] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [probeBusy, setProbeBusy] = useState<'dry-run' | 'preflight' | null>(null);
  const [enqueueBusy, setEnqueueBusy] = useState(false);
  const [probeResult, setProbeResult] = useState<ProbeResult | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [duplicateConflict, setDuplicateConflict] = useState<DuplicateConflict | null>(
    null,
  );
  const [quotaError, setQuotaError] = useState<string | null>(null);

  const isAdmin = Boolean(capabilities?.principal?.roles?.includes('admin'));

  const cleanSpec = sanitizeSpecForMode(spec);
  const missingRemoteEndpoint =
    cleanSpec.remote_endpoint !== null &&
    cleanSpec.remote_endpoint !== undefined &&
    !cleanSpec.remote_endpoint.trim();
  const tokenGroups = buildCliTokenGroups(cleanSpec);
  const command = formatCliCommand(tokenGroups);
  const warnings = clientSideSpecWarnings(cleanSpec, catalog);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API may require user gesture focus
    }
  }

  async function handleProbe(kind: 'dry-run' | 'preflight') {
    setSubmitError(null);
    setDuplicateConflict(null);
    setQuotaError(null);
    if (missingRemoteEndpoint) {
      setSubmitError('--remote-endpoint is required in Remote Endpoint mode.');
      return;
    }
    setProbeBusy(kind);
    try {
      const res =
        kind === 'dry-run'
          ? await dryRunJob(cleanSpec)
          : await preflightJob(cleanSpec);
      setProbeResult(res);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : `${kind} failed`);
    } finally {
      setProbeBusy(null);
    }
  }

  async function handleEnqueue(forceRerun = false) {
    setSubmitError(null);
    setDuplicateConflict(null);
    setQuotaError(null);
    if (missingRemoteEndpoint) {
      setSubmitError('--remote-endpoint is required in Remote Endpoint mode.');
      return;
    }
    setEnqueueBusy(true);
    try {
      const idempotencyKey =
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? crypto.randomUUID()
          : undefined;
      const job = await createJob(cleanSpec, priority, {
        idempotencyKey,
        forceRerun,
      });
      onEnqueued(job);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        setDuplicateConflict({
          message: err.message,
          code: err.code ?? 'duplicate_submission',
          existingJobId: err.existingJobId ?? null,
          existingRunId: err.existingRunId ?? null,
        });
      } else if (
        err instanceof ApiError &&
        (err.status === 402 || err.status === 429)
      ) {
        const quota = capabilities?.quota;
        const quotaDetail =
          quota && !quota.unlimited && quota.remaining != null
            ? ` Remaining ${quota.label.toLowerCase()}: ${quota.remaining}${quota.limit != null ? `/${quota.limit}` : ''} ${quota.unit}.`
            : '';
        setQuotaError(`${err.message}${quotaDetail}`);
      } else {
        setSubmitError(err instanceof Error ? err.message : 'Failed to enqueue job');
      }
    } finally {
      setEnqueueBusy(false);
    }
  }

  return (
    <aside className="panel-surface rounded-md p-4 space-y-4 min-w-0 lg:sticky lg:top-18 lg:max-h-[calc(100vh-5rem)] lg:overflow-y-auto">
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-3">
        <div className="flex items-center gap-2 min-w-0">
          <Terminal className="w-4 h-4 text-[var(--accent)] shrink-0" />
          <h2 className="text-xs font-semibold uppercase tracking-wider truncate">
            CLI Contract Preview
          </h2>
          <FieldHelp
            title="CLI Contract Preview"
            text="Preview of the gbench CLI flags for the active mode and target. Backend-managed flags (--format, --results-dir, --dry-run, and disallowed --tokenizer-trust-remote-code) are omitted; quoted values remain shell-safe."
          />
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="px-2 py-1 rounded text-[11px] font-mono panel-elevated hover:border-[var(--border-strong)] flex items-center gap-1 shrink-0 cursor-pointer"
        >
          {copied ? (
            <>
              <Check className="w-3 h-3 text-[var(--emerald)]" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3 h-3" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>

      <pre className="panel-inset rounded p-3 text-[11px] font-mono leading-relaxed overflow-x-auto whitespace-pre-wrap [overflow-wrap:anywhere] text-[var(--ink-primary)] max-h-64 overflow-y-auto">
        <code>
          <span className="font-bold text-[var(--accent)]">gbench</span>
          {tokenGroups.length > 0 && (
            <span className="text-[var(--ink-muted)]">{' \\\n'}</span>
          )}
          {tokenGroups.map((group, idx) => (
            <span key={`grp-${idx}-${group[0] ?? ''}`}>
              {'  '}
              {renderTokenGroup(group, `grp-${idx}`)}
              {idx < tokenGroups.length - 1 ? (
                <span className="text-[var(--ink-muted)]">{' \\\n'}</span>
              ) : null}
            </span>
          ))}
        </code>
      </pre>

      {warnings.length > 0 && (
        <div className="rounded p-2.5 bg-[var(--amber-soft)] border border-[var(--amber)]/30 space-y-1">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[var(--amber)]">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>Contract Pre-Checks ({warnings.length})</span>
          </div>
          <ul className="space-y-1 text-[11px] text-[var(--ink-primary)] pl-5 list-disc">
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {duplicateConflict && (
        <div className="rounded p-2.5 bg-[var(--amber-soft)] border border-[var(--amber)]/40 text-[11px] space-y-2">
          <div className="flex items-start gap-2 text-[var(--amber)]">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="space-y-0.5 min-w-0">
              <div className="font-semibold">
                Duplicate Submission ({duplicateConflict.code})
              </div>
              <div className="text-[var(--ink-primary)] break-words">
                {duplicateConflict.message}
              </div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 pl-6">
            {duplicateConflict.existingRunId && onOpenRun ? (
              <button
                type="button"
                onClick={() => onOpenRun(duplicateConflict.existingRunId!)}
                className="px-2 py-1 rounded text-[10px] font-mono font-semibold bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40 hover:bg-[var(--accent)] hover:text-[var(--accent-ink)] transition-colors cursor-pointer"
              >
                Open Existing Run →
              </button>
            ) : onOpenQueue ? (
              <button
                type="button"
                onClick={onOpenQueue}
                className="px-2 py-1 rounded text-[10px] font-mono font-semibold bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40 hover:bg-[var(--accent)] hover:text-[var(--accent-ink)] transition-colors cursor-pointer"
              >
                View in Queue →
              </button>
            ) : null}
            {isAdmin && (
              <button
                type="button"
                disabled={enqueueBusy}
                onClick={() => void handleEnqueue(true)}
                className="px-2 py-1 rounded text-[10px] font-mono font-semibold panel-elevated border border-[var(--amber)]/40 text-[var(--amber)] hover:border-[var(--amber)] disabled:opacity-50 cursor-pointer"
              >
                Force Re-run
              </button>
            )}
          </div>
        </div>
      )}

      {quotaError && (
        <div className="rounded p-2.5 bg-[var(--amber-soft)] border border-[var(--amber)]/40 text-[11px] text-[var(--ink-primary)] flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[var(--amber)]" />
          <div className="space-y-0.5">
            <div className="font-semibold text-[var(--amber)]">Quota Limit Reached</div>
            <div>{quotaError}</div>
          </div>
        </div>
      )}

      {submitError && (
        <div className="rounded p-2.5 bg-[var(--crimson-soft)] border border-[var(--crimson)]/30 text-[11px] text-[var(--crimson)] flex items-start gap-2">
          <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{submitError}</span>
        </div>
      )}

      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={() => handleProbe('dry-run')}
          disabled={probeBusy !== null}
          className="px-3 py-2 rounded text-xs font-medium panel-elevated hover:border-[var(--border-strong)] disabled:opacity-50 cursor-pointer"
        >
          {probeBusy === 'dry-run' ? 'Running…' : 'Dry-Run'}
        </button>
        <button
          type="button"
          onClick={() => handleProbe('preflight')}
          disabled={probeBusy !== null || cleanSpec.mode !== 'evals'}
          title={
            cleanSpec.mode !== 'evals'
              ? 'Preflight applies to Public Evals runs'
              : 'Validate suites, datasets, Docker, and endpoint'
          }
          className="px-3 py-2 rounded text-xs font-medium panel-elevated hover:border-[var(--border-strong)] disabled:opacity-40 flex items-center justify-center gap-1 cursor-pointer"
        >
          <Wrench className="w-3.5 h-3.5" />
          <span>{probeBusy === 'preflight' ? 'Checking…' : 'Preflight'}</span>
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-[var(--border-hairline)]">
        <div className="flex items-center gap-1 shrink-0">
          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
            Priority
          </label>
          <FieldHelp
            title="Queue Priority"
            text="Scheduling priority (-100 to 100). Higher priority queued jobs are dispatched before lower priority jobs when GPUs are available."
          />
        </div>
        <input
          type="number"
          min={-100}
          max={100}
          value={priorityDraft !== null ? priorityDraft : String(priority)}
          onFocus={() => setPriorityDraft(String(priority))}
          onChange={(e) => {
            const raw = e.target.value;
            setPriorityDraft(raw);
            const trimmed = raw.trim();
            if (trimmed !== '' && trimmed !== '-') {
              const n = Math.trunc(Number(trimmed));
              if (Number.isFinite(n)) {
                setPriority(Math.min(100, Math.max(-100, n)));
              }
            }
          }}
          onBlur={() => {
            const raw = (priorityDraft ?? '').trim();
            const parsed = raw === '' || raw === '-' ? 0 : Math.trunc(Number(raw));
            const clamped = Number.isFinite(parsed)
              ? Math.min(100, Math.max(-100, parsed))
              : 0;
            setPriority(clamped);
            setPriorityDraft(null);
          }}
          className="input-instrument w-20 px-2 py-1.5 rounded text-xs font-mono"
        />
        <button
          type="button"
          onClick={() => void handleEnqueue(false)}
          disabled={enqueueBusy}
          className="flex-1 min-w-[130px] whitespace-nowrap py-2 px-4 rounded text-xs font-semibold bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-50 flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span>{enqueueBusy ? 'Enqueuing…' : 'Enqueue Job'}</span>
        </button>
      </div>

      {probeResult && (
        <div className="space-y-1.5 pt-2 border-t border-[var(--border-hairline)]">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
            <span
              className={`inline-flex items-center gap-1 font-semibold ${
                probeResult.ok ? 'text-[var(--emerald)]' : 'text-[var(--crimson)]'
              }`}
            >
              {probeResult.ok ? (
                <CheckCircle2 className="w-3.5 h-3.5" />
              ) : (
                <XCircle className="w-3.5 h-3.5" />
              )}
              <span>
                {probeResult.ok ? 'PROBE PASSED' : 'PROBE FAILED'} (exit{' '}
                {probeResult.exit_code})
              </span>
            </span>
            <button
              type="button"
              onClick={() => setProbeResult(null)}
              className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              Dismiss
            </button>
          </div>
          <pre className="panel-inset rounded p-2.5 text-[11px] font-mono max-h-56 overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere] text-[var(--ink-secondary)]">
            {probeResult.output || '(no output)'}
          </pre>
        </div>
      )}
    </aside>
  );
}
