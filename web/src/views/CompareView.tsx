import { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Gauge,
  GitCompare,
  Info,
  Plus,
  X,
} from 'lucide-react';
import { compareRuns } from '../api/client';
import {
  evalDeltaColorClass,
  formatEvalDelta,
  formatEvalScore,
} from '../utils/scoreFormat';
import type {
  CompareResponse,
  FailureDetail,
  RunDetail,
  RunIndexEntry,
  SummaryRecord,
} from '../types/gbench';

interface CompareViewProps {
  availableRuns: RunIndexEntry[];
  selectedRunIds: string[];
  onChangeRunIds: (ids: string[]) => void;
  onOpenRun: (runId: string) => void;
}

interface EvalRowKey {
  key: string;
  evalName: string;
  modelShort: string;
  thinking: boolean;
}

interface PerfRowKey {
  key: string;
  benchmarkType: string;
  modelShort: string;
  campaign: string;
  modality: string;
  config: string;
}

interface StressRowKey {
  key: string;
  benchmarkType: string;
  modelShort: string;
  campaign: string;
  modality: string;
}

const SERVING_TYPES = new Set(['serving', 'serving_multimodal']);
const THROUGHPUT_TYPES = new Set(['throughput', 'throughput_multimodal']);
const STRESS_TYPES = new Set(['stress_test', 'stress_test_multimodal']);

function getRunRecords(run: RunDetail): SummaryRecord[] {
  const models = run.summary?.models ?? [];
  const failures = run.summary?.failures ?? [];
  const base = run.summary ? models : run.results;
  return [...base, ...failures];
}

function isFailedSummaryRecord(run: RunDetail, rec: SummaryRecord): boolean {
  if ((run.summary?.failures ?? []).includes(rec) || rec.failed === true) {
    return true;
  }
  const st = String(rec.status ?? '').toLowerCase();
  return st === 'error' || st === 'timeout' || st === 'skipped';
}

function failureReasonText(
  info: FailureDetail | SummaryRecord | undefined,
  fallback = 'Failed',
): string {
  return (
    info?.error ??
    info?.accuracy_withheld_reason ??
    info?.skip_reason ??
    (info && 'failure_kind' in info ? info.failure_kind : undefined) ??
    fallback
  );
}

function renderStatusBadgeCell(runId: string, label: string, title: string) {
  return (
    <td key={runId} className="py-2 px-3 text-right">
      <span
        className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--rose-soft)] text-[var(--rose)] whitespace-nowrap"
        title={title}
      >
        {label}
      </span>
    </td>
  );
}

function recordModelShort(rec: SummaryRecord): string {
  return String(rec.model_short ?? rec.model_name ?? rec.model ?? '');
}

function pickLatencyMs(rec: SummaryRecord, metric: 'ttft' | 'tpot'): number | null {
  const keys = [
    `${metric}_p50_ms`,
    `median_${metric}_ms`,
    `median_${metric}_ms_mean`,
    `mean_${metric}_ms`,
    `mean_${metric}_ms_mean`,
  ];
  for (const k of keys) {
    const val = rec[k];
    if (typeof val === 'number' && !Number.isNaN(val)) return val;
  }
  return null;
}

function pickThroughputTokPerSec(rec: SummaryRecord): number | null {
  const isServing = SERVING_TYPES.has(rec.benchmark_type ?? '');
  const keys = isServing
    ? [
        'output_throughput_mean',
        'output_throughput',
        'output_token_throughput',
        'output_tokens_per_second_mean',
        'output_tokens_per_second',
      ]
    : [
        'output_tokens_per_second_mean',
        'output_tokens_per_second',
        'output_throughput_mean',
        'output_throughput',
        'output_token_throughput',
      ];
  for (const k of keys) {
    const val = rec[k];
    if (typeof val === 'number' && !Number.isNaN(val)) return val;
  }
  return null;
}

function stressCertLabel(rec: SummaryRecord): string {
  const cert = rec.certification;
  const outcome = cert?.outcome;
  const isCertified = Boolean(rec.max_sustainable_qps_certified || cert?.certified);
  const isLowerBound =
    outcome === 'certified_lower_bound' ||
    (isCertified &&
      (outcome === 'lower_bound' ||
        cert?.censored_at_cap === true ||
        (Array.isArray(cert?.interval) &&
          cert.interval.length >= 2 &&
          cert.interval[1] === null) ||
        (typeof cert?.note === 'string' &&
          cert.note.toLowerCase().includes('lower bound')) ||
        (typeof cert?.resolution_pct === 'number' && cert.resolution_pct > 9.1)));
  if (isLowerBound) return 'CERTIFIED LOWER BOUND';
  if (isCertified) return 'CERTIFIED';
  if (outcome === 'censored') return 'CENSORED';
  if (outcome === 'refuted') return 'REFUTED';
  if (rec.no_rate_reason && String(rec.no_rate_reason).toLowerCase().includes('client')) {
    return 'CLIENT_BOUND';
  }
  return 'UNCERTIFIED';
}

function classifyPerfKind(rec: SummaryRecord): 'perf' | 'stress' | null {
  const bt = rec.benchmark_type ?? '';
  if (SERVING_TYPES.has(bt) || THROUGHPUT_TYPES.has(bt)) return 'perf';
  if (STRESS_TYPES.has(bt)) return 'stress';
  if (bt) return null;
  if (rec.stress_test === true || Array.isArray(rec.sweep_points)) return 'stress';
  if (pickLatencyMs(rec, 'ttft') !== null || pickThroughputTokPerSec(rec) !== null) {
    return 'perf';
  }
  return null;
}

/**
 * Identity of a serving or throughput configuration. Serving varies by batch size.
 * Offline throughput varies by input and output length and does not use the batch
 * size: its results record "N/A" and its failures record the configured value.
 */
function perfRowKey(rec: SummaryRecord): PerfRowKey {
  const benchmarkType = String(rec.benchmark_type ?? 'serving');
  const modelShort = recordModelShort(rec);
  const campaign = String(rec.campaign ?? 'default');
  const isMm = Boolean(rec.multimodal || benchmarkType.endsWith('_multimodal'));
  const modality = isMm ? 'MM' : 'Text';
  // Multimodal results also record a measured input length; failures only the nominal one.
  const config = THROUGHPUT_TYPES.has(benchmarkType)
    ? `in${rec.input_length_nominal ?? rec.input_length ?? '—'} / out${rec.output_length ?? '—'}`
    : `batch ${rec.batch_size ?? '—'}`;
  const key = [benchmarkType, modelShort, campaign, modality, config].join('\u0000');
  return { key, benchmarkType, modelShort, campaign, modality, config };
}

export function CompareView({
  availableRuns,
  selectedRunIds,
  onChangeRunIds,
  onOpenRun,
}: CompareViewProps) {
  const [candidateId, setCandidateId] = useState('');
  const [data, setData] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (selectedRunIds.length === 0) {
      setData(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    compareRuns(selectedRunIds)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Comparison failed');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRunIds]);

  function addRun(id: string) {
    if (!id || selectedRunIds.includes(id)) return;
    onChangeRunIds([...selectedRunIds, id]);
    setCandidateId('');
  }

  function removeRun(id: string) {
    onChangeRunIds(selectedRunIds.filter((r) => r !== id));
  }

  const runs = data?.runs ?? [];
  const scaffoldDiffs = Array.isArray(data?.scaffold_diffs)
    ? data.scaffold_diffs
    : [];
  const failureDiffs = Array.isArray(data?.failure_diffs)
    ? data.failure_diffs
    : [];

  const isLikeForLike = Boolean(data?.comparable);
  const hasDivergence = Boolean(
    data &&
      !data.comparable &&
      (data.divergences.length > 0 ||
        scaffoldDiffs.length > 0 ||
        failureDiffs.length > 0),
  );

  // Collect union of eval rows keyed by (eval_name, model_short, thinking)
  const evalRowMap = new Map<string, EvalRowKey>();
  const perfRowMap = new Map<string, PerfRowKey>();
  const stressRowMap = new Map<string, StressRowKey>();

  for (const r of runs) {
    for (const m of getRunRecords(r)) {
      if (
        m.benchmark_type === 'eval' ||
        (typeof m.eval_name === 'string' && m.eval_name.trim().length > 0)
      ) {
        const evalName = String(m.eval_name ?? '').trim();
        if (!evalName) continue;
        const modelShort = recordModelShort(m);
        const thinking = Boolean(m.thinking);
        const key = `${evalName}\u0000${modelShort}\u0000${thinking ? '1' : '0'}`;
        if (!evalRowMap.has(key)) {
          evalRowMap.set(key, { key, evalName, modelShort, thinking });
        }
        continue;
      }

      const perfKind = classifyPerfKind(m);
      const benchmarkType = String(m.benchmark_type ?? (perfKind === 'stress' ? 'stress_test' : 'serving'));
      const modelShort = recordModelShort(m);
      const campaign = String(m.campaign ?? 'default');
      const isMm = Boolean(m.multimodal || benchmarkType.endsWith('_multimodal'));
      const modality = isMm ? 'MM' : 'Text';

      if (perfKind === 'perf') {
        const row = perfRowKey(m);
        if (!perfRowMap.has(row.key)) perfRowMap.set(row.key, row);
      } else if (perfKind === 'stress') {
        const key = `${benchmarkType}\u0000${modelShort}\u0000${campaign}\u0000${modality}`;
        if (!stressRowMap.has(key)) {
          stressRowMap.set(key, {
            key,
            benchmarkType,
            modelShort,
            campaign,
            modality,
          });
        }
      }
    }
  }

  const evalRows = Array.from(evalRowMap.values()).sort(
    (a, b) =>
      a.evalName.localeCompare(b.evalName) ||
      a.modelShort.localeCompare(b.modelShort) ||
      Number(a.thinking) - Number(b.thinking),
  );
  const perfRows = Array.from(perfRowMap.values()).sort(
    (a, b) =>
      a.benchmarkType.localeCompare(b.benchmarkType) ||
      a.campaign.localeCompare(b.campaign) ||
      a.modality.localeCompare(b.modality) ||
      a.modelShort.localeCompare(b.modelShort) ||
      a.config.localeCompare(b.config, undefined, { numeric: true }),
  );
  const stressRows = Array.from(stressRowMap.values()).sort(
    (a, b) =>
      a.campaign.localeCompare(b.campaign) ||
      a.modality.localeCompare(b.modality) ||
      a.modelShort.localeCompare(b.modelShort),
  );
  const hasSpecdec = runs.some((r) =>
    getRunRecords(r).some((m) => m.benchmark_type === 'specdec'),
  );

  function findEvalRecord(
    run: RunDetail | undefined,
    row: EvalRowKey,
  ): SummaryRecord | undefined {
    if (!run) return undefined;
    return getRunRecords(run).find(
      (m) =>
        String(m.eval_name ?? '').trim() === row.evalName &&
        recordModelShort(m) === row.modelShort &&
        Boolean(m.thinking) === row.thinking,
    );
  }

  function findPerfRecord(
    run: RunDetail | undefined,
    row: PerfRowKey,
  ): SummaryRecord | undefined {
    if (!run) return undefined;
    return getRunRecords(run).find(
      (m) => classifyPerfKind(m) === 'perf' && perfRowKey(m).key === row.key,
    );
  }

  function findStressRecord(
    run: RunDetail | undefined,
    row: StressRowKey,
  ): SummaryRecord | undefined {
    if (!run) return undefined;
    return getRunRecords(run).find((m) => {
      if (classifyPerfKind(m) !== 'stress') return false;
      const bt = String(m.benchmark_type ?? 'stress_test');
      const isMm = Boolean(m.multimodal || bt.endsWith('_multimodal'));
      const mod = isMm ? 'MM' : 'Text';
      return (
        bt === row.benchmarkType &&
        recordModelShort(m) === row.modelShort &&
        String(m.campaign ?? 'default') === row.campaign &&
        mod === row.modality
      );
    });
  }

  return (
    <div className="space-y-4">
      {/* Run Selector Bar */}
      <div className="panel-surface rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <GitCompare className="w-4 h-4 text-[var(--accent)]" />
            <h1 className="text-xs font-semibold uppercase tracking-wider">
              Side-by-Side Comparison (Scaffold-Gated)
            </h1>
          </div>

          <div className="flex items-center gap-2 min-w-0 max-w-full flex-wrap">
            <select
              value={candidateId}
              onChange={(e) => setCandidateId(e.target.value)}
              className="input-instrument px-2.5 py-1.5 rounded text-xs font-mono max-w-xs min-w-0 flex-1"
            >
              <option value="">Add run to compare…</option>
              {availableRuns
                .filter((r) => !selectedRunIds.includes(r.run_id))
                .map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.models[0] ?? 'model'}
                  </option>
                ))}
            </select>
            <button
              type="button"
              disabled={!candidateId}
              onClick={() => addRun(candidateId)}
              className="px-3 py-1.5 rounded text-xs font-mono panel-elevated hover:border-[var(--accent)] disabled:opacity-40 inline-flex items-center gap-1 cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              Add
            </button>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {selectedRunIds.length === 0 ? (
            <span className="text-xs font-mono text-[var(--ink-secondary)]">
              Select 2 or more runs from Results Explorer or via the dropdown above.
            </span>
          ) : (
            selectedRunIds.map((rid, i) => (
              <span
                key={rid}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-mono panel-elevated"
              >
                <span className="text-[10px] text-[var(--accent)]">
                  #{i + 1}
                </span>
                <button
                  type="button"
                  onClick={() => onOpenRun(rid)}
                  className="hover:underline cursor-pointer"
                >
                  {rid}
                </button>
                <button
                  type="button"
                  onClick={() => removeRun(rid)}
                  className="text-[var(--ink-secondary)] hover:text-[var(--rose)] cursor-pointer"
                  aria-label={`Remove ${rid}`}
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))
          )}
        </div>
      </div>

      {loading && (
        <div className="panel-surface rounded-md p-6 text-center text-xs font-mono text-[var(--ink-secondary)]">
          Auditing scaffold_id and run_shape comparability…
        </div>
      )}

      {error && (
        <div className="panel-surface rounded-md p-4 text-xs font-mono text-[var(--crimson)]">
          {error}
        </div>
      )}

      {data && runs.length > 0 && (
        <>
          {/* Scaffold Gate & Divergence Banner */}
          <div
            className={`rounded-md p-4 border space-y-2 ${
              isLikeForLike
                ? 'bg-[var(--emerald-soft)] border-[var(--emerald)]/30'
                : hasDivergence
                  ? 'bg-[var(--amber-soft)] border-[var(--amber)]/35'
                  : 'panel-surface border-[var(--border-strong)]'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold">
                {isLikeForLike ? (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-[var(--emerald)] shrink-0" />
                    <span className="text-[var(--emerald)]">
                      Like-for-Like Match Confirmed
                    </span>
                  </>
                ) : hasDivergence ? (
                  <>
                    <AlertTriangle className="w-4 h-4 text-[var(--amber)] shrink-0" />
                    <span className="text-[var(--amber)]">
                      Configuration Divergence Detected — Not Strictly Comparable
                    </span>
                  </>
                ) : (
                  <>
                    <Info className="w-4 h-4 text-[var(--ink-secondary)] shrink-0" />
                    <span className="text-[var(--ink-primary)]">
                      Provenance Incomplete / Single Run
                    </span>
                  </>
                )}
              </div>

              <div className="text-[11px] font-mono text-[var(--ink-primary)] min-w-0 break-all">
                Scaffolds:{' '}
                {data.scaffold_ids.length > 0 ? data.scaffold_ids.join(', ') : '—'}
              </div>
            </div>

            {!isLikeForLike && !hasDivergence && (
              <div className="text-[11px] font-mono text-[var(--ink-secondary)]">
                Select at least 2 runs with a recorded scaffold_id to verify like-for-like comparability.
              </div>
            )}

            {data.divergences.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
                  Diverging fields:
                </span>
                {data.divergences.map((key) => (
                  <span
                    key={key}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono font-semibold ${
                      key === 'scaffold_id'
                        ? 'bg-[var(--rose-soft)] text-[var(--rose)] border border-[var(--rose)]/40'
                        : 'bg-[var(--bg-surface)] text-[var(--amber)] border border-[var(--amber)]/30'
                    }`}
                  >
                    {key}
                  </span>
                ))}
              </div>
            )}

            {scaffoldDiffs.length > 0 && (
              <div className="pt-2 border-t border-[var(--border-hairline)]/60 space-y-2">
                <div className="text-[11px] font-mono font-semibold text-[var(--ink-secondary)]">
                  Scaffold differences:
                </div>
                {scaffoldDiffs.map((diff, idx) => {
                  const fieldEntries = Object.entries(diff.fields ?? {});
                  const idEntries = Object.entries(diff.scaffold_ids ?? {});
                  return (
                    <div
                      key={`${diff.pillar}-${idx}`}
                      className="panel-inset rounded p-2.5 text-[11px] font-mono space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 min-w-0">
                        <span className="font-semibold text-[var(--ink-primary)]">
                          {diff.pillar || 'unknown'}
                        </span>
                        {idEntries.length > 0 && (
                          <span className="text-[10px] text-[var(--ink-secondary)] min-w-0 max-w-full break-all">
                            {idEntries
                              .map(([rid, sid]) => `${rid}: ${sid ?? 'none'}`)
                              .join(' · ')}
                          </span>
                        )}
                      </div>
                      {fieldEntries.length > 0 && (
                        <div className="space-y-1">
                          {fieldEntries.map(([field, vals]) => {
                            const byRun = diff.values_by_run?.[field];
                            const showAllRuns = Boolean(
                              byRun && runs.length > 2,
                            );
                            return (
                              <div
                                key={field}
                                className="flex flex-wrap items-baseline gap-1.5 text-[10px] min-w-0"
                              >
                                <span className="font-semibold text-[var(--amber)]">
                                  {field}:
                                </span>
                                {showAllRuns && byRun ? (
                                  <span className="text-[var(--ink-primary)] min-w-0 max-w-full break-all">
                                    {runs
                                      .map((runItem) => {
                                        const hasVal = Object.prototype.hasOwnProperty.call(
                                          byRun,
                                          runItem.run_id,
                                        );
                                        const formatted = hasVal
                                          ? JSON.stringify(byRun[runItem.run_id])
                                          : '—';
                                        return `${runItem.run_id}: ${formatted}`;
                                      })
                                      .join(' · ')}
                                  </span>
                                ) : (
                                  <>
                                    <span className="text-[var(--ink-secondary)] min-w-0 max-w-full break-all">
                                      {vals?.baseline === undefined
                                        ? '—'
                                        : JSON.stringify(vals.baseline)}
                                    </span>
                                    <span className="text-[var(--ink-muted)]">→</span>
                                    <span className="text-[var(--ink-primary)] min-w-0 max-w-full break-all">
                                      {vals?.candidate === undefined
                                        ? '—'
                                        : JSON.stringify(vals.candidate)}
                                    </span>
                                  </>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {failureDiffs.length > 0 && (
              <div className="pt-2 border-t border-[var(--border-hairline)]/60 space-y-2">
                <div className="text-[11px] font-mono font-semibold text-[var(--rose)]">
                  Configuration failures:
                </div>
                {failureDiffs.map((fdiff, idx) => {
                  const title = fdiff.eval_name || fdiff.benchmark_type || 'unknown';
                  return (
                    <div
                      key={`${title}-${fdiff.model ?? ''}-${idx}`}
                      className="panel-inset rounded p-2.5 text-[11px] font-mono space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-[var(--ink-primary)] min-w-0 break-words">
                          {title}
                          {fdiff.model
                            ? ` · ${fdiff.model}${fdiff.format ? ` (${fdiff.format})` : ''}`
                            : ''}
                        </span>
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                          {runs.map((runItem) => {
                            const st = fdiff.statuses?.[runItem.run_id] ?? 'missing';
                            const cls =
                              st === 'failed'
                                ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                : st === 'completed'
                                  ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                  : 'panel-surface text-[var(--ink-muted)]';
                            const failInfo = fdiff.failures?.[runItem.run_id];
                            return (
                              <span
                                key={runItem.run_id}
                                className={`px-1.5 py-0.5 rounded max-w-full break-all ${cls}`}
                                title={
                                  failInfo ? failureReasonText(failInfo) : undefined
                                }
                              >
                                {runItem.run_id}: {st}
                              </span>
                            );
                          })}
                        </div>
                      </div>
                      {Object.entries(fdiff.failures ?? {}).map(([rid, info]) => {
                        const showFormat = info.format && (!fdiff.model || info.format !== fdiff.format);
                        const subjLabel =
                          info.model && (info.model !== fdiff.model || showFormat)
                            ? `${info.model}${info.format ? ` (${info.format})` : ''} · `
                            : showFormat ? `${info.format} · ` : '';
                        const detailText = failureReasonText(info);
                        return (
                          <div
                            key={rid}
                            className="text-[10px] text-[var(--rose)] whitespace-pre-wrap break-words"
                            title={detailText}
                          >
                            {rid} ({info.failure_kind ?? info.status ?? 'error'}):{' '}
                            {subjLabel}
                            {detailText}
                          </div>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Provenance & run_shape Matrix */}
          <div className="panel-surface rounded-md overflow-hidden">
            <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] text-xs font-semibold uppercase tracking-wider">
              Run Shape &amp; Provenance Matrix
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse font-mono">
                <thead>
                  <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                    <th className="text-left py-2 px-3">Run ID</th>
                    <th className="text-left py-2 px-2">Models</th>
                    <th className="text-left py-2 px-2">Commit</th>
                    <th className="text-left py-2 px-2">Scaffold ID</th>
                    <th className="text-left py-2 px-2">Run Shape</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => {
                    const models = r.summary?.models ?? [];
                    const scaff =
                      models.find((m) => m.scaffold_id)?.scaffold_id ?? '—';
                    const shape = models.find((m) => m.run_shape)?.run_shape ?? null;
                    return (
                      <tr
                        key={r.run_id}
                        className="border-b border-[var(--border-hairline)]/60"
                      >
                        <td className="py-2 px-3 font-semibold">{r.run_id}</td>
                        <td className="py-2 px-2">{r.models.join(', ') || '—'}</td>
                        <td className="py-2 px-2" title={r.gbench_commit ?? undefined}>
                          {r.gbench_commit ? r.gbench_commit.slice(0, 8) : '—'}
                        </td>
                        <td className="py-2 px-2">
                          <div
                            className="max-w-[180px] truncate"
                            title={scaff !== '—' ? String(scaff) : undefined}
                          >
                            {String(scaff)}
                          </div>
                        </td>
                        <td className="py-2 px-2 text-[11px] text-[var(--ink-secondary)] max-w-md break-all">
                          {shape ? JSON.stringify(shape) : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Eval Suite Side-by-Side Table */}
          {evalRows.length > 0 && (
            <div className="panel-surface rounded-md overflow-hidden">
              <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] text-xs font-semibold uppercase tracking-wider">
                Eval Suite Score Matrix
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse font-mono">
                  <thead>
                    <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                      <th className="text-left py-2 px-3 min-w-[200px]">Suite / Model / Thinking</th>
                      {runs.map((r, i) => (
                        <th key={r.run_id} className="text-right py-2 px-3 min-w-[120px] whitespace-nowrap">
                          #{i + 1} {r.run_id}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {evalRows.map((row) => {
                      const baseRec = findEvalRecord(runs[0], row);
                      const baseAcc =
                        typeof baseRec?.accuracy === 'number' ? baseRec.accuracy : null;
                      return (
                        <tr
                          key={row.key}
                          className="border-b border-[var(--border-hairline)]/60"
                        >
                          <td className="py-2 px-3">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-semibold">{row.evalName}</span>
                              <span
                                className={`px-1.5 py-0.5 rounded text-[10px] ${
                                  row.thinking
                                    ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                                    : 'panel-inset text-[var(--ink-secondary)]'
                                }`}
                              >
                                {row.thinking ? 'thinking' : 'no-think'}
                              </span>
                            </div>
                            {row.modelShort && (
                              <div className="text-[10px] text-[var(--ink-secondary)]">
                                {row.modelShort}
                              </div>
                            )}
                          </td>
                          {runs.map((r, idx) => {
                            const rec = findEvalRecord(r, row);
                            if (!rec) {
                              return (
                                <td
                                  key={r.run_id}
                                  className="py-2 px-3 text-right text-[var(--ink-muted)]"
                                >
                                  —
                                </td>
                              );
                            }
                            if (
                              isFailedSummaryRecord(r, rec) ||
                              rec.accuracy === null ||
                              rec.accuracy === undefined
                            ) {
                              const recFailed = isFailedSummaryRecord(r, rec);
                              return renderStatusBadgeCell(
                                r.run_id,
                                recFailed ? 'FAILED' : '— (withheld)',
                                failureReasonText(rec, recFailed ? 'Failed' : 'Withheld'),
                              );
                            }
                            const delta =
                              idx > 0 && baseAcc !== null ? rec.accuracy - baseAcc : null;
                            return (
                              <td key={r.run_id} className="py-2 px-3 text-right whitespace-nowrap">
                                <span>{formatEvalScore(rec)}</span>
                                {delta !== null && (
                                  <span
                                    className={`ml-1.5 text-[10px] ${evalDeltaColorClass(delta, rec)}`}
                                  >
                                    ({formatEvalDelta(delta, rec)})
                                  </span>
                                )}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Performance, Stress & SpecDec Comparison Section */}
          {(perfRows.length > 0 || stressRows.length > 0 || hasSpecdec) && (
            <div className="space-y-4">
              {perfRows.length > 0 && (
                <div className="panel-surface rounded-md overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
                    <Gauge className="w-4 h-4 text-[var(--accent)]" />
                    <span>Serving &amp; Throughput Comparison</span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs border-collapse font-mono">
                      <thead>
                        <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                          <th className="text-left py-2 px-3 min-w-[200px]">Configuration</th>
                          {runs.map((r, i) => (
                            <th key={r.run_id} className="text-right py-2 px-3 min-w-[120px] whitespace-nowrap">
                              #{i + 1} {r.run_id}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {perfRows.map((row) => {
                          const baseRec = findPerfRecord(runs[0], row);
                          const baseTps = baseRec
                            ? pickThroughputTokPerSec(baseRec)
                            : null;
                          return (
                            <tr
                              key={row.key}
                              className="border-b border-[var(--border-hairline)]/60"
                            >
                              <td className="py-2 px-3">
                                <div className="font-semibold">
                                  {row.benchmarkType} · {row.campaign} ({row.modality})
                                </div>
                                <div className="text-[10px] text-[var(--ink-secondary)]">
                                  {row.modelShort || 'default model'} · {row.config}
                                </div>
                              </td>
                              {runs.map((r, idx) => {
                                const rec = findPerfRecord(r, row);
                                if (!rec) {
                                  return (
                                    <td
                                      key={r.run_id}
                                      className="py-2 px-3 text-right text-[var(--ink-muted)]"
                                    >
                                      —
                                    </td>
                                  );
                                }
                                if (isFailedSummaryRecord(r, rec)) {
                                  return renderStatusBadgeCell(
                                    r.run_id,
                                    'FAILED',
                                    failureReasonText(rec),
                                  );
                                }
                                const ttft = pickLatencyMs(rec, 'ttft');
                                const tpot = pickLatencyMs(rec, 'tpot');
                                const tps = pickThroughputTokPerSec(rec);
                                const deltaTps =
                                  idx > 0 && tps !== null && baseTps !== null
                                    ? tps - baseTps
                                    : null;
                                return (
                                  <td key={r.run_id} className="py-2 px-3 text-right">
                                    <div className="whitespace-nowrap">
                                      {tps !== null ? `${tps.toFixed(1)} tok/s` : '—'}
                                      {deltaTps !== null && (
                                        <span
                                          className={`ml-1 text-[10px] ${
                                            deltaTps > 0
                                              ? 'text-[var(--emerald)]'
                                              : deltaTps < 0
                                                ? 'text-[var(--rose)]'
                                                : 'text-[var(--ink-secondary)]'
                                          }`}
                                        >
                                          ({deltaTps >= 0 ? '+' : ''}
                                          {deltaTps.toFixed(1)})
                                        </span>
                                      )}
                                    </div>
                                    <div className="text-[10px] text-[var(--ink-secondary)] whitespace-nowrap">
                                      TTFT {ttft !== null ? `${ttft.toFixed(1)}ms` : '—'} ·
                                      TPOT {tpot !== null ? `${tpot.toFixed(1)}ms` : '—'}
                                    </div>
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {stressRows.length > 0 && (
                <div className="panel-surface rounded-md overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-[var(--border-hairline)] flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
                    <Activity className="w-4 h-4 text-[var(--accent)]" />
                    <span>Stress Capacity Comparison</span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs border-collapse font-mono">
                      <thead>
                        <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                          <th className="text-left py-2 px-3 min-w-[200px]">Stress Sweep</th>
                          {runs.map((r, i) => (
                            <th key={r.run_id} className="text-right py-2 px-3 min-w-[120px] whitespace-nowrap">
                              #{i + 1} {r.run_id}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {stressRows.map((row) => {
                          const baseRec = findStressRecord(runs[0], row);
                          const baseQps =
                            typeof baseRec?.max_sustainable_qps === 'number'
                              ? baseRec.max_sustainable_qps
                              : null;
                          return (
                            <tr
                              key={row.key}
                              className="border-b border-[var(--border-hairline)]/60"
                            >
                              <td className="py-2 px-3">
                                <div className="font-semibold">
                                  {row.campaign} ({row.modality})
                                </div>
                                <div className="text-[10px] text-[var(--ink-secondary)]">
                                  {row.modelShort || 'default model'} · {row.benchmarkType}
                                </div>
                              </td>
                              {runs.map((r, idx) => {
                                const rec = findStressRecord(r, row);
                                if (!rec) {
                                  return (
                                    <td
                                      key={r.run_id}
                                      className="py-2 px-3 text-right text-[var(--ink-muted)]"
                                    >
                                      —
                                    </td>
                                  );
                                }
                                if (isFailedSummaryRecord(r, rec)) {
                                  return renderStatusBadgeCell(
                                    r.run_id,
                                    'FAILED',
                                    failureReasonText(rec),
                                  );
                                }
                                const qps =
                                  typeof rec.max_sustainable_qps === 'number'
                                    ? rec.max_sustainable_qps
                                    : null;
                                const deltaQps =
                                  idx > 0 && qps !== null && baseQps !== null
                                    ? qps - baseQps
                                    : null;
                                const certLabel = stressCertLabel(rec);
                                return (
                                  <td key={r.run_id} className="py-2 px-3 text-right">
                                    <div className="whitespace-nowrap">
                                      {qps !== null ? `${qps.toFixed(2)} req/s` : '—'}
                                      {deltaQps !== null && (
                                        <span
                                          className={`ml-1 text-[10px] ${
                                            deltaQps > 0
                                              ? 'text-[var(--emerald)]'
                                              : deltaQps < 0
                                                ? 'text-[var(--rose)]'
                                                : 'text-[var(--ink-secondary)]'
                                          }`}
                                        >
                                          ({deltaQps >= 0 ? '+' : ''}
                                          {deltaQps.toFixed(2)})
                                        </span>
                                      )}
                                    </div>
                                    <div className="text-[10px] text-[var(--ink-secondary)] whitespace-nowrap">
                                      {certLabel}
                                      {typeof rec.p99_ttft_ms === 'number' &&
                                        ` · TTFT99 ${rec.p99_ttft_ms.toFixed(0)}ms`}
                                    </div>
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* SpecDec / MTP Speedup & Acceptance Comparison */}
              {hasSpecdec && (
                <div className="panel-surface rounded-md overflow-hidden">
                  <h2 className="px-4 py-2.5 border-b border-[var(--border-hairline)] text-xs font-semibold uppercase tracking-wider">
                    Speculative Decoding &amp; MTP Comparison
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs border-collapse font-mono">
                      <thead>
                        <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                          <th className="text-left py-2 px-3 min-w-[200px]">Metric</th>
                          {runs.map((r, i) => (
                            <th key={r.run_id} className="py-2 px-3 text-right min-w-[120px] whitespace-nowrap">
                              {i === 0 ? 'Baseline: ' : ''}
                              {r.run_id}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(() => {
                          type SdPoint = {
                            label: string;
                            overall: Record<string, unknown>;
                          };
                          const byRun = runs.map((r) => {
                            const map = new Map<string, SdPoint>();
                            const recs = getRunRecords(r).filter(
                              (m) => m.benchmark_type === 'specdec',
                            );
                            for (const rec of recs) {
                              const model = String(rec.model ?? rec.model_short ?? 'model');
                              const cfg = (rec.specdec_config ?? {}) as Record<string, unknown>;
                              const pts =
                                Array.isArray(rec.runs) && rec.runs.length > 0
                                  ? (rec.runs as Array<Record<string, unknown>>)
                                  : [
                                      {
                                        draft_length: cfg.draft_length ?? null,
                                        concurrency: cfg.concurrency ?? 1,
                                        overall: rec.overall ?? {},
                                      },
                                    ];
                              for (const pt of pts) {
                                const dl =
                                  pt.draft_length != null ? String(pt.draft_length) : 'base';
                                const conc = String(pt.concurrency ?? 1);
                                const key = `${model}|g=${dl}|c=${conc}`;
                                const label = `${model} (g=${dl}, c=${conc})`;
                                map.set(key, {
                                  label,
                                  overall: (pt.overall ?? {}) as Record<string, unknown>,
                                });
                              }
                            }
                            return map;
                          });
                          const allKeys: string[] = [];
                          const labels = new Map<string, string>();
                          for (const m of byRun) {
                            for (const [k, v] of m.entries()) {
                              if (!labels.has(k)) {
                                allKeys.push(k);
                                labels.set(k, v.label);
                              } else if (!labels.get(k) && v.label) {
                                labels.set(k, v.label);
                              }
                            }
                          }
                          return allKeys.flatMap((key) => {
                            const prefix =
                              allKeys.length > 1
                                ? `${labels.get(key) || key} - `
                                : '';
                            const baseOv = byRun[0]?.get(key)?.overall ?? {};
                            const baseTok =
                              typeof baseOv.output_tok_s === 'number'
                                ? baseOv.output_tok_s
                                : null;
                            const baseTau =
                              typeof baseOv.mean_acceptance_length === 'number'
                                ? baseOv.mean_acceptance_length
                                : null;
                            return [
                              <tr
                                key={`${key}-tok`}
                                className="border-b border-[var(--border-hairline)]/40"
                              >
                                <td className="py-2 px-3 text-[var(--ink-secondary)]">
                                  {prefix}Output tok/s (Speedup)
                                </td>
                                {byRun.map((m, idx) => {
                                  const ov = m.get(key)?.overall ?? {};
                                  const tok =
                                    typeof ov.output_tok_s === 'number'
                                      ? ov.output_tok_s
                                      : null;
                                  const ratio =
                                    idx > 0 && tok !== null && baseTok !== null && baseTok > 0
                                      ? tok / baseTok
                                      : null;
                                  return (
                                    <td key={runs[idx].run_id} className="py-2 px-3 text-right whitespace-nowrap">
                                      {tok !== null ? `${tok.toFixed(2)} tok/s` : '—'}
                                      {ratio !== null && (
                                        <span
                                          className={`ml-1.5 text-[10px] ${
                                            ratio >= 1
                                              ? 'text-[var(--emerald)]'
                                              : 'text-[var(--rose)]'
                                          }`}
                                        >
                                          ({ratio.toFixed(2)}x)
                                        </span>
                                      )}
                                    </td>
                                  );
                                })}
                              </tr>,
                              <tr
                                key={`${key}-tau`}
                                className="border-b border-[var(--border-hairline)]/40"
                              >
                                <td className="py-2 px-3 text-[var(--ink-secondary)]">
                                  {prefix}Mean tau (tok/step)
                                </td>
                                {byRun.map((m, idx) => {
                                  const ov = m.get(key)?.overall ?? {};
                                  const tau =
                                    typeof ov.mean_acceptance_length === 'number'
                                      ? ov.mean_acceptance_length
                                      : null;
                                  const dTau =
                                    idx > 0 && tau !== null && baseTau !== null
                                      ? tau - baseTau
                                      : null;
                                  return (
                                    <td key={runs[idx].run_id} className="py-2 px-3 text-right whitespace-nowrap">
                                      {tau !== null ? tau.toFixed(3) : '—'}
                                      {dTau !== null && (
                                        <span className="ml-1.5 text-[10px] text-[var(--ink-secondary)]">
                                          ({dTau >= 0 ? '+' : ''}
                                          {dTau.toFixed(3)})
                                        </span>
                                      )}
                                    </td>
                                  );
                                })}
                              </tr>,
                              <tr
                                key={`${key}-acc`}
                                className="border-b border-[var(--border-hairline)]/40"
                              >
                                <td className="py-2 px-3 text-[var(--ink-secondary)]">
                                  {prefix}Draft Acceptance Rate
                                </td>
                                {byRun.map((m, idx) => {
                                  const ov = m.get(key)?.overall ?? {};
                                  const acc =
                                    typeof ov.draft_acceptance_rate_pct === 'number'
                                      ? ov.draft_acceptance_rate_pct
                                      : null;
                                  return (
                                    <td key={runs[idx].run_id} className="py-2 px-3 text-right whitespace-nowrap">
                                      {acc !== null ? `${acc.toFixed(1)}%` : '—'}
                                    </td>
                                  );
                                })}
                              </tr>,
                            ];
                          });
                        })()}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
