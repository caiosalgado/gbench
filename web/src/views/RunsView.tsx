import { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cloud,
  CloudUpload,
  ExternalLink,
  FolderOpen,
  GitCompare,
  HardDrive,
  RefreshCw,
  Search,
  XCircle,
} from 'lucide-react';
import { syncRunToGcs } from '../api/client';
import type { GcsStatus, JobSummary, RunIndexEntry, SyncResponse } from '../types/gbench';

interface RunsViewProps {
  runs: RunIndexEntry[];
  gcs: GcsStatus | null;
  resultsDir: string | null;
  jobs: JobSummary[];
  loading: boolean;
  onRefresh: () => void;
  onOpenRun: (runId: string) => void;
  onCompareRuns: (runIds: string[]) => void;
  onOpenQueue: () => void;
}

function SourceBadge({ source }: { source: RunIndexEntry['source'] }) {
  if (source === 'synced') {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/30">
        <Cloud className="w-3 h-3" />
        Synced
      </span>
    );
  }
  if (source === 'gcs') {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/30">
        <Cloud className="w-3 h-3" />
        GCS
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono panel-elevated text-[var(--ink-secondary)]">
      <HardDrive className="w-3 h-3" />
      Local
    </span>
  );
}

const MODE_LABELS: Record<string, { label: string; sub?: string }> = {
  'text and multimodal (for capable models)': {
    label: 'Performance',
    sub: 'text + mm',
  },
  'text only': { label: 'Performance', sub: 'text' },
  'multimodal only': { label: 'Performance', sub: 'mm' },
  performance: { label: 'Performance' },
  'evals only': { label: 'Public Evals' },
  evals: { label: 'Public Evals' },
  'golden set only': { label: 'Golden Set' },
  golden: { label: 'Golden Set' },
  'quality only': { label: 'Quality' },
  quality: { label: 'Quality' },
  'specdec only': { label: 'SpecDec / MTP' },
  specdec: { label: 'SpecDec / MTP' },
};

function formatModeLabel(rawMode: string | null): { label: string; sub?: string } {
  const trimmed = rawMode?.trim() ?? '';
  if (!trimmed) return { label: '—' };
  const mapped = MODE_LABELS[trimmed.toLowerCase()];
  if (mapped) return mapped;
  return {
    label: trimmed.charAt(0).toUpperCase() + trimmed.slice(1),
  };
}

function isRunComparable(run: RunIndexEntry): boolean | null {
  const models = run.summary?.models ?? [];
  const evalModels = models.filter((m) => m.benchmark_type === 'eval');
  if (evalModels.length > 0) {
    // Treat missing/null leaderboard_comparable on an eval record as
    // non-comparable so unannotated runs never appear clean by omission.
    return evalModels.every((m) => m.leaderboard_comparable === true);
  }
  const flags = models
    .map((m) => m.leaderboard_comparable)
    .filter((v): v is boolean => typeof v === 'boolean');
  if (flags.length === 0) return null;
  return flags.every(Boolean);
}

function countRunFailures(run: RunIndexEntry): number {
  const summary = run.summary;
  if (!summary) return 0;
  const hardFailures = summary.failures?.length ?? 0;
  let verdictFailures = 0;
  for (const m of summary.models ?? []) {
    if (m.failed) {
      verdictFailures += 1;
    } else if (
      m.benchmark_type === 'golden' &&
      (m.status === 'failed' || m.status === 'error')
    ) {
      verdictFailures += 1;
    } else if (m.benchmark_type === 'specdec') {
      const gv = m.golden_verification as { status?: string } | null | undefined;
      if (
        m.status === 'failed' ||
        m.status === 'error' ||
        gv?.status === 'failed' ||
        gv?.status === 'error'
      ) {
        verdictFailures += 1;
      }
    } else if (
      m.benchmark_type === 'quality' &&
      (m.pass_rate === null || m.pass_rate === undefined)
    ) {
      verdictFailures += 1;
    }
  }
  const reported =
    typeof summary.failed_configurations === 'number'
      ? summary.failed_configurations
      : 0;
  return Math.max(reported, hardFailures + verdictFailures);
}

function countRunPartialErrors(run: RunIndexEntry): number {
  const summary = run.summary;
  if (!summary) return 0;
  let cwe = 0;
  for (const m of summary.models ?? []) {
    if (m.failed) continue;
    if (
      m.benchmark_type === 'quality' &&
      (m.pass_rate === null || m.pass_rate === undefined)
    ) {
      continue;
    }
    if (m.status === 'completed_with_errors') {
      cwe += 1;
    }
  }
  const reported =
    typeof summary.completed_with_errors_configurations === 'number'
      ? summary.completed_with_errors_configurations
      : 0;
  return Math.max(reported, cwe);
}

export function RunsView({
  runs,
  gcs,
  resultsDir,
  jobs,
  loading,
  onRefresh,
  onOpenRun,
  onCompareRuns,
  onOpenQueue,
}: RunsViewProps) {
  const [query, setQuery] = useState('');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'gcs_synced' | 'local'>('all');
  const [compFilter, setCompFilter] = useState<'all' | 'comparable' | 'non_comparable'>(
    'all',
  );
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [syncingId, setSyncingId] = useState<string | null>(null);
  const [syncNotice, setSyncNotice] = useState<{
    runId: string;
    res: SyncResponse;
  } | null>(null);
  const [syncError, setSyncError] = useState<string | null>(null);

  const localOnlyCount = useMemo(
    () => runs.filter((r) => r.source === 'local').length,
    [runs],
  );
  const syncedCount = useMemo(
    () => runs.filter((r) => r.source === 'synced').length,
    [runs],
  );
  const gcsOnlyCount = useMemo(
    () => runs.filter((r) => r.source === 'gcs').length,
    [runs],
  );
  const gcsBackedCount = syncedCount + gcsOnlyCount;
  const runningJobsCount = useMemo(
    () => jobs.filter((j) => j.status === 'running').length,
    [jobs],
  );
  const queuedJobsCount = useMemo(
    () => jobs.filter((j) => j.status === 'queued').length,
    [jobs],
  );

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs.filter((r) => {
      if (sourceFilter === 'local' && r.source !== 'local') return false;
      if (sourceFilter === 'gcs_synced' && r.source !== 'gcs' && r.source !== 'synced') {
        return false;
      }
      const comp = isRunComparable(r);
      if (compFilter === 'comparable' && comp !== true) return false;
      if (compFilter === 'non_comparable' && comp !== false) return false;
      if (!q) return true;
      const modeInfo = formatModeLabel(r.benchmark_mode);
      return (
        r.run_id.toLowerCase().includes(q) ||
        r.models.some((m) => m.toLowerCase().includes(q)) ||
        r.tags.some((t) => t.toLowerCase().includes(q)) ||
        (r.benchmark_mode ?? '').toLowerCase().includes(q) ||
        modeInfo.label.toLowerCase().includes(q) ||
        (modeInfo.sub ?? '').toLowerCase().includes(q) ||
        (r.host ?? '').toLowerCase().includes(q)
      );
    });
  }, [runs, query, sourceFilter, compFilter]);

  const visibleRunIds = useMemo(
    () => new Set(filteredRuns.map((r) => r.run_id)),
    [filteredRuns],
  );
  const hiddenSelectedCount = selectedIds.filter((id) => !visibleRunIds.has(id)).length;

  function toggleCompareId(runId: string) {
    setSelectedIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId],
    );
  }

  async function handleSync(runId: string) {
    setSyncingId(runId);
    setSyncNotice(null);
    setSyncError(null);
    try {
      const res = await syncRunToGcs(runId);
      setSyncNotice({ runId, res });
      onRefresh();
    } catch (err) {
      setSyncError(err instanceof Error ? err.message : 'GCS sync failed');
    } finally {
      setSyncingId(null);
    }
  }

  return (
    <div className="space-y-4">
      {/* Index Summary Clarity Bar */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <div className="panel-surface rounded-md p-3 flex items-start gap-2.5">
          <FolderOpen className="w-4 h-4 text-[var(--accent)] shrink-0 mt-0.5" />
          <div className="min-w-0 text-xs">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
              Local Results Directory
            </div>
            <div className="font-mono text-[11px] text-[var(--ink-primary)] truncate" title={resultsDir ?? './results'}>
              {resultsDir ?? './results'}
            </div>
            <div className="text-[11px] font-mono text-[var(--ink-secondary)] mt-0.5">
              {localOnlyCount} local-only · {localOnlyCount + syncedCount} on disk
            </div>
          </div>
        </div>

        <div className="panel-surface rounded-md p-3 flex items-start gap-2.5">
          <Cloud
            className={`w-4 h-4 shrink-0 mt-0.5 ${
              gcs?.configured && gcs?.available
                ? 'text-[var(--emerald)]'
                : 'text-[var(--ink-muted)]'
            }`}
          />
          <div className="min-w-0 text-xs">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
              Private GCS Bucket
            </div>
            {gcs?.configured ? (
              <>
                <div
                  className="font-mono text-[11px] text-[var(--ink-primary)] truncate"
                  title={`gs://${gcs.bucket}/${gcs.prefix}`}
                >
                  gs://{gcs.bucket}/{gcs.prefix}
                </div>
                <div className="text-[11px] font-mono text-[var(--ink-secondary)] mt-0.5">
                  {gcsBackedCount} in GCS ({syncedCount} synced, {gcsOnlyCount} GCS-only)
                  {!gcs.available && (
                    <span className="ml-1.5 text-[var(--amber)]">(client unavailable)</span>
                  )}
                </div>
              </>
            ) : (
              <>
                <div className="font-mono text-[11px] text-[var(--ink-secondary)]">
                  GCS not configured
                </div>
                <div className="text-[11px] font-mono text-[var(--ink-muted)] mt-0.5">
                  Pass --gcs-bucket to index &amp; sync remote runs
                </div>
              </>
            )}
          </div>
        </div>

        <div className="panel-surface rounded-md p-3 flex items-start gap-2.5">
          <Activity
            className={`w-4 h-4 shrink-0 mt-0.5 ${
              runningJobsCount > 0 ? 'text-[var(--accent)]' : 'text-[var(--ink-muted)]'
            }`}
          />
          <div className="min-w-0 flex-1 text-xs">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
              Active Queue Status
            </div>
            {runningJobsCount > 0 || queuedJobsCount > 0 ? (
              <div className="flex flex-wrap items-center justify-between gap-2 mt-0.5">
                <div>
                  <div className="font-mono text-[11px] text-[var(--ink-primary)]">
                    {runningJobsCount} running · {queuedJobsCount} queued
                  </div>
                  <div className="text-[10px] font-mono text-[var(--ink-secondary)]">
                    In-flight jobs appear here upon completion
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onOpenQueue}
                  className="px-2 py-1 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40 hover:border-[var(--accent)] cursor-pointer shrink-0"
                >
                  View Queue →
                </button>
              </div>
            ) : (
              <>
                <div className="font-mono text-[11px] text-[var(--ink-secondary)]">
                  0 active jobs
                </div>
                <div className="text-[11px] font-mono text-[var(--ink-muted)] mt-0.5">
                  Completed runs are indexed automatically
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="panel-surface rounded-md p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[260px]">
          <div className="relative flex-1 min-w-[200px] max-w-sm">
            <Search className="w-3.5 h-3.5 text-[var(--ink-muted)] absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter by run ID, model, tag, mode, or host…"
              className="input-instrument w-full pl-8 pr-3 py-1.5 rounded text-xs"
            />
          </div>

          <div className="inline-flex flex-wrap max-w-full items-center gap-1 rounded panel-inset p-0.5" role="group" aria-label="Source filter">
            {(
              [
                ['all', `All (${runs.length})`],
                ['gcs_synced', `GCS / Synced (${gcsBackedCount})`],
                ['local', `Local Only (${localOnlyCount})`],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setSourceFilter(key)}
                className={`px-2.5 py-1 rounded text-[11px] font-mono transition-colors cursor-pointer whitespace-nowrap ${
                  sourceFilter === key
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <select
            value={compFilter}
            onChange={(e) =>
              setCompFilter(
                e.target.value as 'all' | 'comparable' | 'non_comparable',
              )
            }
            className="input-instrument px-2.5 py-1.5 rounded text-xs font-mono"
          >
            <option value="all">Comparability: All</option>
            <option value="comparable">Comparable Only</option>
            <option value="non_comparable">Non-Comparable</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {selectedIds.length > 0 && hiddenSelectedCount > 0 && (
            <span className="text-[11px] font-mono text-[var(--amber)] px-2 py-1 rounded bg-[var(--amber-soft)] border border-[var(--amber)]/30">
              {selectedIds.length} selected ({hiddenSelectedCount} hidden by filter) ·{' '}
              <button
                type="button"
                onClick={() => setSelectedIds([])}
                className="underline cursor-pointer"
              >
                Clear
              </button>
            </span>
          )}
          {selectedIds.length >= 2 && (
            <button
              type="button"
              onClick={() => onCompareRuns(selectedIds)}
              className="px-3 py-1.5 rounded text-xs font-semibold bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] flex items-center gap-1.5 cursor-pointer"
            >
              <GitCompare className="w-3.5 h-3.5" />
              <span>Compare ({selectedIds.length})</span>
            </button>
          )}
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="px-3 py-1.5 rounded text-xs font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh Index</span>
          </button>
        </div>
      </div>

      {syncNotice && (
        <div
          className={`rounded-md p-3 border text-xs font-mono flex items-center justify-between gap-2 ${
            syncNotice.res.status === 'synced'
              ? 'bg-[var(--emerald-soft)] text-[var(--emerald)] border-[var(--emerald)]/30'
              : syncNotice.res.status === 'redaction_failed'
                ? 'bg-[var(--crimson-soft)] text-[var(--crimson)] border-[var(--crimson)]/30'
                : 'bg-[var(--amber-soft)] text-[var(--amber)] border-[var(--amber)]/30'
          }`}
        >
          <div className="flex items-center gap-2 min-w-0 flex-1">
            {syncNotice.res.status === 'synced' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0" />
            ) : (
              <AlertTriangle className="w-4 h-4 shrink-0" />
            )}
            <span className="min-w-0 break-all">
              Sync for <strong>{syncNotice.runId}</strong>: {syncNotice.res.status}
              {syncNotice.res.gcs_uri ? ` → ${syncNotice.res.gcs_uri}` : ''}
              {typeof syncNotice.res.uploaded_files === 'number'
                ? ` (${syncNotice.res.uploaded_files} files, ${syncNotice.res.redacted_files ?? 0} redacted)`
                : ''}
              {syncNotice.res.error ? ` — ${syncNotice.res.error}` : ''}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setSyncNotice(null)}
            className="underline cursor-pointer shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {syncError && (
        <div className="rounded-md p-3 border bg-[var(--crimson-soft)] text-[var(--crimson)] border-[var(--crimson)]/30 text-xs font-mono flex items-center gap-2">
          <XCircle className="w-4 h-4 shrink-0" />
          <span className="min-w-0 break-all">{syncError}</span>
        </div>
      )}

      <div className="panel-surface rounded-md overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[10px] font-mono uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                <th className="py-2.5 px-3 w-8 text-center">Cmp</th>
                <th className="text-left py-2.5 px-3">Run ID / Host</th>
                <th className="text-left py-2.5 px-2">Models</th>
                <th className="text-left py-2.5 px-2">Mode</th>
                <th className="text-left py-2.5 px-2">Integrity</th>
                <th className="text-left py-2.5 px-2">Source</th>
                <th className="text-left py-2.5 px-2">Commit / Tags</th>
                <th className="text-right py-2.5 px-3">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredRuns.length === 0 ? (
                <tr>
                  <td
                    colSpan={8}
                    className="py-10 text-center text-xs font-mono text-[var(--ink-secondary)]"
                  >
                    {loading
                      ? 'Scanning local results and private GCS bucket…'
                      : 'No benchmark runs match the active filters.'}
                  </td>
                </tr>
              ) : (
                filteredRuns.map((run) => {
                  const comp = isRunComparable(run);
                  const failures = countRunFailures(run);
                  const partialErrors = countRunPartialErrors(run);
                  const checked = selectedIds.includes(run.run_id);
                  const modeInfo = formatModeLabel(run.benchmark_mode);
                  const inProgress = jobs.some(
                    (j) => j.status === 'running' && j.run_id === run.run_id,
                  );
                  return (
                    <tr
                      key={run.run_id}
                      onClick={() => onOpenRun(run.run_id)}
                      className="border-b border-[var(--border-hairline)]/60 hover:bg-[var(--bg-elevated)]/40 cursor-pointer"
                    >
                      <td
                        className="py-2.5 px-3 text-center"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleCompareId(run.run_id)}
                          aria-label={`Select ${run.run_id} for comparison`}
                          className="accent-[var(--accent)]"
                        />
                      </td>
                      <td className="py-2.5 px-3">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono font-semibold text-[var(--ink-primary)]">
                            {run.run_id}
                          </span>
                          {inProgress && (
                            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/30">
                              <span className="w-1.5 h-1.5 rounded-full bg-[var(--emerald)] shrink-0" />
                              IN PROGRESS
                            </span>
                          )}
                        </div>
                        <div className="font-mono text-[10px] text-[var(--ink-secondary)]">
                          {run.host ?? 'unknown host'} · {run.started_at}
                        </div>
                      </td>
                      <td
                        className="py-2.5 px-2 font-mono text-[11px] max-w-[240px] truncate"
                        title={run.models.length > 0 ? run.models.join(', ') : undefined}
                      >
                        {run.models.length > 0 ? run.models.join(', ') : '—'}
                      </td>
                      <td
                        className="py-2.5 px-2 font-mono text-[11px]"
                        title={run.benchmark_mode ?? undefined}
                      >
                        <div className="inline-flex items-center gap-1.5 whitespace-nowrap">
                          <span className="text-[var(--ink-primary)]">
                            {modeInfo.label}
                          </span>
                          {modeInfo.sub && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] panel-inset border border-[var(--border-hairline)] text-[var(--ink-secondary)]">
                              {modeInfo.sub}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-2.5 px-2">
                        <div className="flex flex-wrap items-center gap-1">
                          {comp === true && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--emerald-soft)] text-[var(--emerald)] whitespace-nowrap">
                              Comparable
                            </span>
                          )}
                          {comp === false && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)] whitespace-nowrap">
                              Non-Comparable
                            </span>
                          )}
                          {failures > 0 && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--rose-soft)] text-[var(--rose)] whitespace-nowrap">
                              {failures} fail
                            </span>
                          )}
                          {partialErrors > 0 && (
                            <span
                              className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)] whitespace-nowrap"
                              title="Completed with errors (partial-error caveat; score kept)"
                            >
                              {partialErrors} partial err
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-2.5 px-2">
                        <SourceBadge source={run.source} />
                      </td>
                      <td className="py-2.5 px-2 font-mono text-[10px]">
                        <div className="flex flex-wrap items-center gap-1">
                          {run.gbench_commit && (
                            <span className="text-[var(--ink-secondary)]">
                              {run.gbench_commit.slice(0, 8)}
                            </span>
                          )}
                          {run.tags.slice(0, 3).map((tag) => (
                            <span
                              key={tag}
                              className="inline-block px-1.5 py-0.5 rounded panel-inset text-[var(--ink-secondary)]"
                            >
                              {tag}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td
                        className="py-2.5 px-3 text-right"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center justify-end gap-1.5 whitespace-nowrap">
                          {run.local_path && (
                            <button
                              type="button"
                              disabled={
                                syncingId === run.run_id ||
                                !(gcs?.configured && gcs?.available)
                              }
                              title={
                                gcs?.configured && gcs?.available
                                  ? 'Run redact_tree() and upload to private GCS'
                                  : 'Configure --gcs-bucket / GBENCH_GCS_BUCKET to sync'
                              }
                              onClick={() => handleSync(run.run_id)}
                              className="px-2 py-1 rounded text-[10px] font-mono panel-elevated border border-[var(--border-hairline)] text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40 disabled:hover:border-[var(--border-hairline)] disabled:hover:text-[var(--ink-primary)] inline-flex items-center gap-1 cursor-pointer transition-colors"
                            >
                              <CloudUpload className="w-3 h-3" />
                              <span>{syncingId === run.run_id ? 'Syncing…' : 'Sync'}</span>
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => onOpenRun(run.run_id)}
                            className="px-2 py-1 rounded text-[10px] font-mono panel-elevated border border-[var(--border-hairline)] text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)] inline-flex items-center gap-1 cursor-pointer transition-colors"
                          >
                            <span>Inspect</span>
                            <ExternalLink className="w-3 h-3" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
