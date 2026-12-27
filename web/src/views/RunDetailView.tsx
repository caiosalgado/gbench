import { Fragment, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CloudUpload,
  Copy,
  Cpu,
  Download,
  Eye,
  FileCode2,
  GitCompare,
  Server,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import {
  buildDownloadUrl,
  fetchRunArtifactText,
  fetchRunDetail,
  syncRunToGcs,
  type ArtifactPreviewResult,
} from '../api/client';
import { PerfCharts } from '../components/PerfCharts';
import { TraceInspector } from '../components/TraceInspector';
import { formatEvalScore } from '../utils/scoreFormat';
import type {
  CatalogResponse,
  GcsStatus,
  GoldenTaskItem,
  GoldenTaskMessage,
  RunDetail,
  SummaryRecord,
} from '../types/gbench';

interface RunDetailViewProps {
  runId: string;
  gcs: GcsStatus | null;
  catalog?: CatalogResponse | null;
  onBack: () => void;
  onCompare: (runId: string) => void;
}

function formatMessageContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === 'string') return part;
        if (part && typeof part === 'object') {
          const rec = part as Record<string, unknown>;
          if (rec.type === 'text' && typeof rec.text === 'string') return rec.text;
          if (rec.type === 'image_url' || rec.type === 'image') return '[image attachment]';
          if (rec.type === 'input_audio' || rec.type === 'audio_url' || rec.type === 'audio') {
            return '[audio attachment]';
          }
          if (typeof rec.type === 'string') return `[${rec.type}]`;
          return JSON.stringify(rec);
        }
        return String(part ?? '');
      })
      .filter(Boolean)
      .join('\n');
  }
  if (content === null || content === undefined) return '';
  return JSON.stringify(content, null, 2);
}

function extractGoldenCaseVersions(metadata: Record<string, unknown> | null): Record<string, string> {
  const out: Record<string, string> = {};
  if (!metadata || !Array.isArray(metadata.conditions)) return out;
  for (const cond of metadata.conditions) {
    if (!cond || typeof cond !== 'object') continue;
    const scaffold = (cond as Record<string, unknown>).scaffold;
    if (!scaffold || typeof scaffold !== 'object') continue;
    const versions = (scaffold as Record<string, unknown>).case_versions;
    if (!versions || typeof versions !== 'object') continue;
    for (const [k, v] of Object.entries(versions as Record<string, unknown>)) {
      if (typeof v === 'string' && v.trim()) out[k] = v.trim();
    }
  }
  return out;
}

function formatQuestionsCell(rec: SummaryRecord): string {
  const tot = rec.total_questions;
  const plan =
    rec.eval_limit_plan && typeof rec.eval_limit_plan === 'object'
      ? rec.eval_limit_plan
      : null;
  const attemptsObj =
    rec.attempts && typeof rec.attempts === 'object' ? rec.attempts : null;
  const kRaw =
    plan?.attempts_per_sample ??
    attemptsObj?.attempts_per_sample ??
    rec.attempt_count ??
    (typeof rec.attempts === 'number' ? rec.attempts : undefined);
  const k = typeof kRaw === 'number' && Number.isFinite(kRaw) ? Math.trunc(kRaw) : 1;
  const planSamples =
    typeof plan?.samples === 'number' && Number.isFinite(plan.samples)
      ? Math.trunc(plan.samples)
      : 0;

  if (typeof tot !== 'number' || Number.isNaN(tot)) {
    if (k > 1 && planSamples > 0) {
      return `${planSamples}×${k}`;
    }
    return '—';
  }
  if (k > 1) {
    if (planSamples > 0 && planSamples * k === tot) {
      return `${planSamples}×${k} (${tot})`;
    }
    if (tot >= k && tot % k === 0) {
      return `${Math.round(tot / k)}×${k} (${tot})`;
    }
  }
  return String(tot);
}

function reconciles(
  correct: unknown,
  denominators: Array<unknown>,
  accuracy: unknown,
): boolean {
  if (typeof accuracy !== 'number' || Number.isNaN(accuracy)) {
    return true;
  }
  if (typeof correct !== 'number' || Number.isNaN(correct)) {
    return false;
  }
  const dens = denominators.filter(
    (d): d is number => typeof d === 'number' && !Number.isNaN(d) && d > 0,
  );
  if (dens.length === 0) {
    return correct === 0;
  }
  return dens.some((d) => Math.abs((100.0 * correct) / d - accuracy) <= 0.011);
}

function formatCorrectCell(rec: SummaryRecord): string {
  if (rec.higher_is_better === false) return '—';
  if (rec.accuracy === null || rec.accuracy === undefined) return '—';
  const correct = rec.correct_answers;
  if (typeof correct !== 'number' || Number.isNaN(correct)) return '—';
  const effN =
    rec.effective_n !== undefined && rec.effective_n !== null
      ? rec.effective_n
      : rec.total_questions;
  if (!reconciles(correct, [effN, rec.total_questions], rec.accuracy)) {
    return '—';
  }
  return String(correct);
}

function extractMaxCvPercent(detail: RunDetail, records: SummaryRecord[]): number {
  const meta = detail.metadata ?? {};
  for (const candidate of [meta.max_cv_percent, meta.min_acceptable_cv_percent]) {
    if (typeof candidate === 'number' && Number.isFinite(candidate) && candidate > 0) {
      return candidate;
    }
  }
  for (const rec of records) {
    const shape = rec.run_shape;
    const candidates = [
      rec.max_cv_percent,
      rec.min_acceptable_cv_percent,
      shape?.max_cv_percent,
      shape?.min_acceptable_cv_percent,
    ];
    for (const candidate of candidates) {
      if (typeof candidate === 'number' && Number.isFinite(candidate) && candidate > 0) {
        return candidate;
      }
    }
  }
  return 5;
}

function isEvalRecord(r: SummaryRecord): boolean {
  if (r.benchmark_type === 'eval') return true;
  if (typeof r.eval_name === 'string' && r.eval_name.trim().length > 0) return true;
  if (
    r.accuracy !== undefined &&
    r.benchmark_type !== 'golden' &&
    r.benchmark_type !== 'quality'
  ) {
    return true;
  }
  return false;
}

function evalRecordDedupKey(r: SummaryRecord, fallbackIdx: number): string {
  const suite = String(r.eval_name ?? `suite_${fallbackIdx}`);
  const model = String(r.model_short ?? r.model_name ?? r.model ?? '');
  const thinking = r.thinking ? '1' : '0';
  const fmt = String(r.format ?? '');
  return `${suite}\u0000${model}\u0000${thinking}\u0000${fmt}`;
}

interface GoldenCategoryRow {
  category: string;
  total: number;
  applicable: number;
  passed: number;
  na: number;
  status: string;
}

function goldenCategoryBreakdown(
  taskResults: NonNullable<SummaryRecord['task_results']>,
): GoldenCategoryRow[] {
  const buckets = new Map<
    string,
    { category: string; total: number; passed: number; na: number; statuses: Set<string> }
  >();
  for (const task of taskResults) {
    const category = task.category || 'uncategorized';
    let b = buckets.get(category);
    if (!b) {
      b = { category, total: 0, passed: 0, na: 0, statuses: new Set() };
      buckets.set(category, b);
    }
    b.total += 1;
    const st = task.status || 'error';
    b.statuses.add(st);
    if (st === 'passed') b.passed += 1;
    else if (st === 'not_applicable') b.na += 1;
  }
  const rows: GoldenCategoryRow[] = [];
  for (const b of buckets.values()) {
    let status = 'passed';
    if (b.statuses.has('error')) status = 'error';
    else if (b.statuses.has('failed')) status = 'failed';
    else if (b.na === b.total && b.passed === 0) status = 'not_applicable';
    rows.push({
      category: b.category,
      total: b.total,
      applicable: b.total - b.na,
      passed: b.passed,
      na: b.na,
      status,
    });
  }
  const rank: Record<string, number> = { error: 0, failed: 1, passed: 2, not_applicable: 3 };
  return rows.sort(
    (a, b) => (rank[a.status] ?? 4) - (rank[b.status] ?? 4) || a.category.localeCompare(b.category),
  );
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function uniqueNonEmptyStrings(values: Array<unknown>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const v of values) {
    if (typeof v !== 'string') continue;
    const trimmed = v.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

function extractProvenanceIds(
  detail: RunDetail,
  records: SummaryRecord[],
  kind: 'subject_id' | 'scaffold_id',
): string[] {
  const candidates: Array<unknown> = [];
  for (const rec of records) {
    candidates.push(rec[kind]);
  }
  const meta = asRecord(detail.metadata);
  if (meta) {
    candidates.push(meta[kind]);
    const conditions = Array.isArray(meta.conditions) ? meta.conditions : [];
    for (const rawCond of conditions) {
      const cond = asRecord(rawCond);
      if (!cond) continue;
      candidates.push(cond[kind]);
      if (kind === 'subject_id') {
        const subject = asRecord(cond.subject);
        if (subject) candidates.push(subject.subject_id);
      } else {
        const scaffold = asRecord(cond.scaffold);
        if (scaffold) candidates.push(scaffold.scaffold_id);
      }
    }
  }
  return uniqueNonEmptyStrings(candidates);
}

function extractTags(detail: RunDetail): string[] {
  const meta = asRecord(detail.metadata);
  const metaTags = meta && Array.isArray(meta.tags) ? meta.tags : [];
  return uniqueNonEmptyStrings([...(detail.tags ?? []), ...metaTags]);
}

function extractGcsUri(detail: RunDetail, gcs: GcsStatus | null): string | null {
  if (typeof detail.gcs_uri === 'string' && detail.gcs_uri.trim()) {
    return detail.gcs_uri.trim();
  }
  const meta = asRecord(detail.metadata);
  if (meta && typeof meta.gcs_uri === 'string' && meta.gcs_uri.trim()) {
    return meta.gcs_uri.trim();
  }
  if (detail.gcs_prefix) {
    return `gs://${gcs?.bucket ?? 'bucket'}/${detail.gcs_prefix}`;
  }
  return null;
}

interface EnvModelInfo {
  id: string;
  totalParamsB: number | null;
  maxContextLength: number | null;
  category: string | null;
  supportsMultimodal: boolean | null;
  supportsAudio: boolean | null;
  revision: string | null;
}

interface EnvServerInfo {
  model: string | null;
  packageVersion: string | null;
  endpoint: string | null;
  toolCallParser: string | null;
  reasoningParser: string | null;
  vllmServeArgs: string[];
}

interface ExecutionEnvInfo {
  models: EnvModelInfo[];
  gpuModels: string[];
  selectedGpus: string[];
  tensorParallel: number | null;
  dataParallel: number | null;
  gpuMemoryUtilization: number | null;
  servers: EnvServerInfo[];
  hasAny: boolean;
}

function extractExecutionEnvironment(
  rawMeta: Record<string, unknown> | null,
): ExecutionEnvInfo {
  const meta = asRecord(rawMeta);
  if (!meta) {
    return {
      models: [],
      gpuModels: [],
      selectedGpus: [],
      tensorParallel: null,
      dataParallel: null,
      gpuMemoryUtilization: null,
      servers: [],
      hasAny: false,
    };
  }

  const models: EnvModelInfo[] = [];
  const rawModels = Array.isArray(meta.model_metadata) ? meta.model_metadata : [];
  for (const item of rawModels) {
    const m = asRecord(item);
    if (!m) continue;
    const id =
      (typeof m.id === 'string' && m.id.trim()) ||
      (typeof m.name === 'string' && m.name.trim()) ||
      (typeof m.short_name === 'string' && m.short_name.trim()) ||
      'unknown';
    models.push({
      id,
      totalParamsB: typeof m.total_params_b === 'number' ? m.total_params_b : null,
      maxContextLength:
        typeof m.max_context_length === 'number' ? m.max_context_length : null,
      category: typeof m.category === 'string' ? m.category : null,
      supportsMultimodal:
        typeof m.supports_multimodal === 'boolean' ? m.supports_multimodal : null,
      supportsAudio:
        typeof m.supports_audio === 'boolean' ? m.supports_audio : null,
      revision: typeof m.revision === 'string' && m.revision.trim() ? m.revision.trim() : null,
    });
  }

  const gpuModelCandidates: Array<unknown> = [];
  let condTp: number | null = null;
  let condDp: number | null = null;
  let gpuMemoryUtilization: number | null = null;
  let condVllmVersion: string | null = null;
  let condEndpoint: string | null = null;

  const conditions = Array.isArray(meta.conditions) ? meta.conditions : [];
  for (const rawCond of conditions) {
    const cond = asRecord(rawCond);
    const scaffold = asRecord(cond?.scaffold);
    const pinned = asRecord(scaffold?.pinned);
    const servingEnv = asRecord(pinned?.serving_environment);
    if (!servingEnv) continue;
    if (Array.isArray(servingEnv.gpu_models)) {
      gpuModelCandidates.push(...servingEnv.gpu_models);
    }
    if (condTp === null && typeof servingEnv.tensor_parallel_size === 'number') {
      condTp = servingEnv.tensor_parallel_size;
    }
    if (condDp === null && typeof servingEnv.data_parallel_size === 'number') {
      condDp = servingEnv.data_parallel_size;
    }
    if (
      gpuMemoryUtilization === null &&
      typeof servingEnv.gpu_memory_utilization === 'number'
    ) {
      gpuMemoryUtilization = servingEnv.gpu_memory_utilization;
    }
    if (condEndpoint === null && typeof servingEnv.endpoint === 'string' && servingEnv.endpoint) {
      condEndpoint = servingEnv.endpoint;
    }
    const engine = asRecord(servingEnv.engine);
    if (
      condVllmVersion === null &&
      engine &&
      typeof engine.vllm_version === 'string' &&
      engine.vllm_version.trim()
    ) {
      condVllmVersion = engine.vllm_version.trim();
    }
  }

  const gpuModels = uniqueNonEmptyStrings(gpuModelCandidates);
  const selectedGpus = uniqueNonEmptyStrings(
    Array.isArray(meta.selected_gpus) ? meta.selected_gpus : [],
  );

  const parallel = asRecord(meta.parallel);
  let tensorParallel =
    parallel && typeof parallel.tensor_parallel_size === 'number'
      ? parallel.tensor_parallel_size
      : condTp;
  let dataParallel =
    parallel && typeof parallel.data_parallel_size === 'number'
      ? parallel.data_parallel_size
      : condDp;

  const servers: EnvServerInfo[] = [];
  const rawServers = Array.isArray(meta.native_servers) ? meta.native_servers : [];
  for (const rawSrv of rawServers) {
    const srv = asRecord(rawSrv);
    if (!srv) continue;
    if (tensorParallel === null && typeof srv.tensor_parallel_size === 'number') {
      tensorParallel = srv.tensor_parallel_size;
    }
    if (dataParallel === null && typeof srv.data_parallel_size === 'number') {
      dataParallel = srv.data_parallel_size;
    }
    const vllm = asRecord(srv.vllm);
    const serveSettings = asRecord(srv.serve_settings);
    const rawArgs = Array.isArray(serveSettings?.vllm_serve_args)
      ? serveSettings.vllm_serve_args
      : [];
    servers.push({
      model: typeof srv.model === 'string' ? srv.model : null,
      packageVersion:
        vllm && typeof vllm.package_version === 'string' ? vllm.package_version : null,
      endpoint: typeof srv.endpoint === 'string' ? srv.endpoint : null,
      toolCallParser:
        serveSettings && typeof serveSettings.tool_call_parser === 'string'
          ? serveSettings.tool_call_parser
          : null,
      reasoningParser:
        serveSettings && typeof serveSettings.reasoning_parser === 'string'
          ? serveSettings.reasoning_parser
          : null,
      vllmServeArgs: rawArgs.map((a) => String(a)),
    });
  }

  if (servers.length === 0) {
    const topServe = asRecord(meta.serve_settings);
    const topArgs = Array.isArray(topServe?.vllm_serve_args)
      ? topServe.vllm_serve_args.map((a) => String(a))
      : [];
    const toolCallParser =
      topServe && typeof topServe.tool_call_parser === 'string'
        ? topServe.tool_call_parser
        : null;
    const reasoningParser =
      topServe && typeof topServe.reasoning_parser === 'string'
        ? topServe.reasoning_parser
        : null;
    if (
      condVllmVersion ||
      condEndpoint ||
      toolCallParser ||
      reasoningParser ||
      topArgs.length > 0
    ) {
      servers.push({
        model: null,
        packageVersion: condVllmVersion,
        endpoint: condEndpoint,
        toolCallParser,
        reasoningParser,
        vllmServeArgs: topArgs,
      });
    }
  }

  const hasAny =
    models.length > 0 ||
    gpuModels.length > 0 ||
    selectedGpus.length > 0 ||
    tensorParallel !== null ||
    dataParallel !== null ||
    gpuMemoryUtilization !== null ||
    servers.length > 0;

  return {
    models,
    gpuModels,
    selectedGpus,
    tensorParallel,
    dataParallel,
    gpuMemoryUtilization,
    servers,
    hasAny,
  };
}

export function RunDetailView({
  runId,
  gcs,
  catalog,
  onBack,
  onCompare,
}: RunDetailViewProps) {
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTraceTarget, setActiveTraceTarget] = useState<{
    suite: string;
    model: string | null;
  } | null>(null);
  const [syncMsg, setSyncMsg] = useState<string | null>(null);
  const [syncing, setSyncing] = useState(false);

  const [envExpanded, setEnvExpanded] = useState(true);
  const [goldenTasksCollapsed, setGoldenTasksCollapsed] = useState<
    Record<number, boolean>
  >({});
  const [expandedGoldenTaskKeys, setExpandedGoldenTaskKeys] = useState<
    Record<string, boolean>
  >({});

  const [artifactViewer, setArtifactViewer] = useState<{
    path: string;
    loading: boolean;
    error: string | null;
    preview: ArtifactPreviewResult | null;
  } | null>(null);
  const [copiedArtifact, setCopiedArtifact] = useState(false);
  const [selectedSpecdecPt, setSelectedSpecdecPt] = useState<Record<number, number>>({});
  const artifactAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    artifactAbortRef.current?.abort();
    artifactAbortRef.current = null;
    setLoading(true);
    setError(null);
    setActiveTraceTarget(null);
    setArtifactViewer(null);
    setCopiedArtifact(false);
    setGoldenTasksCollapsed({});
    setExpandedGoldenTaskKeys({});
    fetchRunDetail(runId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load run');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      artifactAbortRef.current?.abort();
    };
  }, [runId]);

  async function handleSync() {
    setSyncing(true);
    setSyncMsg(null);
    try {
      const res = await syncRunToGcs(runId);
      setSyncMsg(
        res.status === 'synced'
          ? `Synced ${res.uploaded_files ?? 0} files to ${res.gcs_uri}`
          : `${res.status}: ${res.error ?? res.reason ?? 'no upload'}`,
      );
      const refreshed = await fetchRunDetail(runId);
      setDetail(refreshed);
    } catch (err) {
      setSyncMsg(err instanceof Error ? err.message : 'Sync failed');
    } finally {
      setSyncing(false);
    }
  }

  async function handleViewArtifact(relPath: string) {
    artifactAbortRef.current?.abort();
    const controller = new AbortController();
    artifactAbortRef.current = controller;
    setCopiedArtifact(false);
    setArtifactViewer({
      path: relPath,
      loading: true,
      error: null,
      preview: null,
    });
    try {
      const preview = await fetchRunArtifactText(runId, relPath, {
        signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        setArtifactViewer({
          path: relPath,
          loading: false,
          error: null,
          preview,
        });
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      setArtifactViewer({
        path: relPath,
        loading: false,
        error: err instanceof Error ? err.message : 'Failed to load artifact',
        preview: null,
      });
    }
  }

  function handleCloseArtifactViewer() {
    artifactAbortRef.current?.abort();
    artifactAbortRef.current = null;
    setArtifactViewer(null);
    setCopiedArtifact(false);
  }

  async function handleCopyArtifact() {
    const text = artifactViewer?.preview?.content;
    if (text === undefined || text === null) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedArtifact(true);
      window.setTimeout(() => {
        setCopiedArtifact(false);
      }, 2000);
    } catch {
      setCopiedArtifact(false);
    }
  }

  function toggleGoldenTask(taskKey: string) {
    setExpandedGoldenTaskKeys((prev) => ({
      ...prev,
      [taskKey]: !prev[taskKey],
    }));
  }

  function toggleGoldenTasksTable(gIdx: number) {
    setGoldenTasksCollapsed((prev) => ({
      ...prev,
      [gIdx]: !prev[gIdx],
    }));
  }

  if (loading) {
    return (
      <div className="panel-surface rounded-md p-8 text-center text-xs font-mono text-[var(--ink-secondary)]">
        Loading run provenance and metrics for {runId}…
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="space-y-3">
        <button
          type="button"
          onClick={onBack}
          className="px-3 py-1.5 rounded text-xs font-mono panel-elevated inline-flex items-center gap-1.5 cursor-pointer"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Runs
        </button>
        <div className="panel-surface rounded-md p-6 text-xs font-mono text-[var(--crimson)]">
          {error || 'Run not found'}
        </div>
      </div>
    );
  }

  const summaryRecords: SummaryRecord[] = detail.summary?.models ?? [];
  const allRecords: SummaryRecord[] =
    summaryRecords.length > 0 ? summaryRecords : detail.results;
  const failureRecords = detail.summary?.failures ?? [];

  const evalSeen = new Set<string>();
  const evalRecords: SummaryRecord[] = [];
  for (const [idx, rec] of [...allRecords, ...failureRecords].entries()) {
    if (!isEvalRecord(rec)) continue;
    const key = evalRecordDedupKey(rec, idx);
    if (evalSeen.has(key)) continue;
    evalSeen.add(key);
    evalRecords.push(rec);
  }

  const qualityRecords = [...allRecords, ...failureRecords].filter(
    (r) => r.benchmark_type === 'quality',
  );
  const goldenRecords = [...allRecords, ...failureRecords].filter(
    (r) => r.benchmark_type === 'golden',
  );
  const specdecRecords = [...allRecords, ...failureRecords].filter(
    (r) => r.benchmark_type === 'specdec',
  );
  const maxCvThreshold = extractMaxCvPercent(detail, allRecords);

  const subjectIds = extractProvenanceIds(detail, allRecords, 'subject_id');
  const scaffoldIds = extractProvenanceIds(detail, allRecords, 'scaffold_id');
  const tags = extractTags(detail);
  const gcsUri = extractGcsUri(detail, gcs);
  const envInfo = extractExecutionEnvironment(detail.metadata);

  const comparabilityReasons = Array.from(
    new Set([
      ...allRecords.flatMap((r) => r.comparability_reasons ?? []),
      ...allRecords
        .map((r) => r.leaderboard_comparable_reason)
        .filter((x): x is string => Boolean(x)),
    ]),
  );
  const compFlags = allRecords
    .map((r) => r.leaderboard_comparable)
    .filter((x): x is boolean => typeof x === 'boolean');
  const isComparable = compFlags.length > 0 ? compFlags.every(Boolean) : null;

  return (
    <div className="space-y-5">
      {/* Top Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={onBack}
          className="px-3 py-1.5 rounded text-xs font-mono panel-elevated hover:border-[var(--border-strong)] inline-flex items-center gap-1.5 cursor-pointer"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Explorer
        </button>

        <div className="flex items-center gap-2">
          {detail.local_path && (
            <button
              type="button"
              disabled={syncing || !(gcs?.configured && gcs?.available)}
              onClick={handleSync}
              className="px-3 py-1.5 rounded text-xs font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-45 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <CloudUpload className="w-3.5 h-3.5" />
              <span>{syncing ? 'Syncing…' : 'Sync to GCS'}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => onCompare(detail.run_id)}
            className="px-3 py-1.5 rounded text-xs font-semibold bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] inline-flex items-center gap-1.5 cursor-pointer"
          >
            <GitCompare className="w-3.5 h-3.5" />
            <span>Compare Run</span>
          </button>
        </div>
      </div>

      {syncMsg && (
        <div className="panel-surface rounded-md p-2.5 text-xs font-mono text-[var(--accent)]">
          {syncMsg}
        </div>
      )}

      {/* Provenance Header */}
      <section className="panel-surface rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-hairline)] pb-3">
          <div className="min-w-0">
            <div className="text-[10px] font-mono uppercase tracking-widest text-[var(--ink-secondary)]">
              Run Provenance Record
            </div>
            <h1 className="text-base font-mono font-semibold mt-0.5 break-all">{detail.run_id}</h1>
            <div className="text-xs font-mono text-[var(--ink-secondary)] mt-1 break-all">
              {detail.models.join(', ') || 'No model metadata'} ·{' '}
              {detail.benchmark_mode || 'benchmark'}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {isComparable === true && (
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-mono font-semibold bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/30">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Leaderboard Comparable
              </span>
            )}
            {isComparable === false && (
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-mono font-semibold bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30">
                <AlertTriangle className="w-3.5 h-3.5" />
                Non-Comparable
              </span>
            )}
            <span className="px-2 py-1 rounded text-[11px] font-mono panel-elevated">
              Source: {detail.source.toUpperCase()}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono">
          <div className="panel-inset rounded p-2.5">
            <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
              subject_id
            </div>
            {subjectIds.length > 0 ? (
              <div className="mt-1 flex flex-wrap gap-1">
                {subjectIds.map((id) => (
                  <span
                    key={id}
                    className="px-1.5 py-0.5 rounded text-[11px] panel-surface border border-[var(--border-hairline)] break-all"
                  >
                    {id}
                  </span>
                ))}
              </div>
            ) : (
              <div className="mt-0.5 text-[var(--ink-muted)]">—</div>
            )}
          </div>

          <div className="panel-inset rounded p-2.5">
            <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
              scaffold_id
            </div>
            {scaffoldIds.length > 0 ? (
              <div className="mt-1 flex flex-wrap gap-1">
                {scaffoldIds.map((id) => (
                  <span
                    key={id}
                    className="px-1.5 py-0.5 rounded text-[11px] panel-surface border border-[var(--border-hairline)] break-all"
                  >
                    {id}
                  </span>
                ))}
              </div>
            ) : (
              <div className="mt-0.5 text-[var(--ink-muted)]">—</div>
            )}
          </div>

          <div className="panel-inset rounded p-2.5">
            <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
              gbench Commit / Host
            </div>
            <div className="mt-0.5 break-words" title={detail.gbench_commit ?? undefined}>
              {detail.gbench_commit ? detail.gbench_commit.slice(0, 12) : '—'} ·{' '}
              {detail.host ?? '—'}
            </div>
          </div>

          <div className="panel-inset rounded p-2.5">
            <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
              GCS URI
            </div>
            <div className="mt-0.5 break-all">
              {gcsUri ?? <span className="text-[var(--ink-muted)]">—</span>}
            </div>
          </div>
        </div>

        {/* Full wrapping Tags row */}
        <div className="panel-inset rounded p-2.5 flex flex-wrap items-center gap-2 text-xs font-mono">
          <span className="text-[10px] uppercase text-[var(--ink-secondary)] shrink-0">
            Tags
          </span>
          {tags.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {tags.map((tag) => (
                <span
                  key={tag}
                  className="px-2 py-0.5 rounded text-[11px] panel-surface border border-[var(--border-hairline)] text-[var(--ink-primary)] break-all"
                >
                  {tag}
                </span>
              ))}
            </div>
          ) : (
            <span className="text-[var(--ink-muted)]">—</span>
          )}
        </div>

        {comparabilityReasons.length > 0 && (
          <div className="rounded p-2.5 bg-[var(--amber-soft)] border border-[var(--amber)]/30 text-xs space-y-1">
            <div className="font-mono font-semibold text-[var(--amber)] text-[11px]">
              Comparability Notes ({comparabilityReasons.length})
            </div>
            <ul className="list-disc pl-5 text-[11px] font-mono text-[var(--ink-primary)] space-y-0.5">
              {comparabilityReasons.map((reason) => (
                <li key={reason} className="break-words max-w-full">{reason}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* Execution Environment & Model Config Card */}
      {envInfo.hasAny && (
        <section className="panel-surface rounded-md overflow-hidden">
          <button
            type="button"
            onClick={() => setEnvExpanded((prev) => !prev)}
            aria-expanded={envExpanded}
            className="w-full px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-left hover:bg-[var(--bg-elevated)]/40 cursor-pointer"
          >
            <div className="flex items-center gap-2">
              {envExpanded ? (
                <ChevronDown className="w-4 h-4 text-[var(--accent)] shrink-0" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[var(--accent)] shrink-0" />
              )}
              <Cpu className="w-4 h-4 text-[var(--accent)] shrink-0" />
              <h2 className="text-xs font-semibold uppercase tracking-wider">
                Execution Environment & Model Config
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-[var(--ink-secondary)] min-w-0 max-w-full">
              {envInfo.models[0]?.id && (
                <span className="px-2 py-0.5 rounded panel-inset border border-[var(--border-hairline)] break-all max-w-full">
                  {envInfo.models[0].id}
                </span>
              )}
              {envInfo.gpuModels[0] && (
                <span className="px-2 py-0.5 rounded panel-inset border border-[var(--border-hairline)] break-all max-w-full">
                  {envInfo.gpuModels[0]}
                </span>
              )}
              {(envInfo.tensorParallel !== null || envInfo.dataParallel !== null) && (
                <span className="px-2 py-0.5 rounded panel-inset border border-[var(--border-hairline)] tabular-nums">
                  TP={envInfo.tensorParallel ?? '—'} · DP={envInfo.dataParallel ?? '—'}
                </span>
              )}
              {envInfo.servers[0]?.packageVersion && (
                <span className="px-2 py-0.5 rounded panel-inset border border-[var(--border-hairline)]">
                  vLLM {envInfo.servers[0].packageVersion}
                </span>
              )}
            </div>
          </button>

          {envExpanded && (
            <div className="px-4 pb-4 pt-1 border-t border-[var(--border-hairline)] grid grid-cols-1 lg:grid-cols-3 gap-3 text-xs font-mono">
              {/* Model(s) */}
              <div className="panel-inset rounded p-3 space-y-2 min-w-0">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-secondary)] font-semibold">
                  Models ({envInfo.models.length})
                </div>
                {envInfo.models.length === 0 ? (
                  <div className="text-[var(--ink-muted)]">No model metadata recorded.</div>
                ) : (
                  <div className="space-y-2.5">
                    {envInfo.models.map((m, idx) => (
                      <div
                        key={`${m.id}-${idx}`}
                        className="panel-surface rounded p-2 border border-[var(--border-hairline)] space-y-1.5"
                      >
                        <div className="font-semibold text-[var(--ink-primary)] break-all">
                          {m.id}
                        </div>
                        <div className="flex flex-wrap gap-1.5 text-[11px]">
                          {m.totalParamsB !== null && (
                            <span className="px-1.5 py-0.5 rounded panel-inset tabular-nums">
                              {m.totalParamsB}B params
                            </span>
                          )}
                          {m.maxContextLength !== null && (
                            <span className="px-1.5 py-0.5 rounded panel-inset tabular-nums">
                              ctx {m.maxContextLength.toLocaleString()}
                            </span>
                          )}
                          {m.category && (
                            <span className="px-1.5 py-0.5 rounded panel-inset">
                              {m.category}
                            </span>
                          )}
                          {m.supportsMultimodal && (
                            <span className="px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--accent)]">
                              vision
                            </span>
                          )}
                          {m.supportsAudio && (
                            <span className="px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--accent)]">
                              audio
                            </span>
                          )}
                          {m.revision && (
                            <span
                              className="px-1.5 py-0.5 rounded panel-inset text-[var(--ink-secondary)]"
                              title={m.revision}
                            >
                              rev {m.revision.slice(0, 10)}
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Hardware & Parallelism */}
              <div className="panel-inset rounded p-3 space-y-2 min-w-0">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-secondary)] font-semibold">
                  Hardware & Parallelism
                </div>
                <dl className="space-y-1.5 text-[11px]">
                  <div className="flex items-start justify-between gap-2">
                    <dt className="text-[var(--ink-secondary)] shrink-0">GPU Model(s)</dt>
                    <dd className="text-right text-[var(--ink-primary)] min-w-0 break-all">
                      {envInfo.gpuModels.length > 0 ? envInfo.gpuModels.join(', ') : '—'}
                    </dd>
                  </div>
                  <div className="flex items-start justify-between gap-2">
                    <dt className="text-[var(--ink-secondary)] shrink-0">Parallelism</dt>
                    <dd className="text-right text-[var(--ink-primary)] tabular-nums min-w-0 break-all">
                      TP={envInfo.tensorParallel ?? '—'} · DP={envInfo.dataParallel ?? '—'}
                    </dd>
                  </div>
                  <div className="flex items-start justify-between gap-2">
                    <dt className="text-[var(--ink-secondary)] shrink-0">
                      gpu_memory_utilization
                    </dt>
                    <dd className="text-right text-[var(--ink-primary)] tabular-nums min-w-0 break-all">
                      {envInfo.gpuMemoryUtilization !== null
                        ? envInfo.gpuMemoryUtilization
                        : '—'}
                    </dd>
                  </div>
                  <div className="space-y-1 pt-1">
                    <dt className="text-[var(--ink-secondary)]">
                      Selected GPUs ({envInfo.selectedGpus.length})
                    </dt>
                    {envInfo.selectedGpus.length > 0 ? (
                      <dd className="flex flex-col gap-1">
                        {envInfo.selectedGpus.map((gpu) => (
                          <span
                            key={gpu}
                            className="px-1.5 py-0.5 rounded panel-surface border border-[var(--border-hairline)] text-[10px] break-all"
                          >
                            {gpu}
                          </span>
                        ))}
                      </dd>
                    ) : (
                      <dd className="text-[var(--ink-muted)]">—</dd>
                    )}
                  </div>
                </dl>
              </div>

              {/* Serving Engine */}
              <div className="panel-inset rounded p-3 space-y-2 min-w-0">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ink-secondary)] font-semibold flex items-center gap-1.5">
                  <Server className="w-3.5 h-3.5 text-[var(--accent)]" />
                  <span>Serving Engine</span>
                </div>
                {envInfo.servers.length === 0 ? (
                  <div className="text-[var(--ink-muted)] text-[11px]">
                    No serving engine metadata recorded.
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {envInfo.servers.map((srv, idx) => (
                      <div
                        key={`srv-${srv.endpoint ?? idx}-${idx}`}
                        className="panel-surface rounded p-2 border border-[var(--border-hairline)] space-y-1.5 text-[11px]"
                      >
                        {srv.model && envInfo.servers.length > 1 && (
                          <div className="font-semibold text-[var(--ink-primary)] break-all max-w-full">
                            {srv.model}
                          </div>
                        )}
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-[var(--ink-secondary)] shrink-0">vLLM</span>
                          <span className="text-right text-[var(--ink-primary)] min-w-0 break-all">
                            {srv.packageVersion ?? '—'}
                          </span>
                        </div>
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-[var(--ink-secondary)] shrink-0">Endpoint</span>
                          <span className="text-right text-[var(--ink-primary)] min-w-0 break-all">
                            {srv.endpoint ?? '—'}
                          </span>
                        </div>
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-[var(--ink-secondary)] shrink-0">
                            tool_call_parser
                          </span>
                          <span className="text-right text-[var(--ink-primary)] min-w-0 break-all">
                            {srv.toolCallParser ?? '—'}
                          </span>
                        </div>
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-[var(--ink-secondary)] shrink-0">
                            reasoning_parser
                          </span>
                          <span className="text-right text-[var(--ink-primary)] min-w-0 break-all">
                            {srv.reasoningParser ?? '—'}
                          </span>
                        </div>
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-[var(--ink-secondary)] shrink-0">
                            vllm_serve_args
                          </span>
                          <span className="text-right text-[var(--ink-primary)] min-w-0 break-all">
                            {srv.vllmServeArgs.length > 0
                              ? srv.vllmServeArgs.join(' ')
                              : '[]'}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Eval Results Table */}
      {evalRecords.length > 0 && (
        <section className="panel-surface rounded-md overflow-hidden">
          <div className="px-4 py-3 border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider">
              Evaluation Suites ({evalRecords.length})
            </h2>
            <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
              Withheld scores are never coerced to 0%
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[10px] font-mono uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                  <th className="text-left py-2.5 px-3">Suite</th>
                  <th className="text-left py-2.5 px-2">Thinking</th>
                  <th className="text-right py-2.5 px-2">Questions (N×k)</th>
                  <th className="text-right py-2.5 px-2">Effective N</th>
                  <th className="text-right py-2.5 px-2">Correct</th>
                  <th className="text-right py-2.5 px-2">Accuracy / Headline</th>
                  <th className="text-left py-2.5 px-2">Integrity / Metrics</th>
                  <th className="text-right py-2.5 px-3">Traces</th>
                </tr>
              </thead>
              <tbody>
                {evalRecords.map((rec, idx) => {
                  const suiteName = String(rec.eval_name ?? `suite_${idx}`);
                  const withheld = rec.accuracy === null || rec.accuracy === undefined;
                  const accStr = formatEvalScore(rec);
                  const effN =
                    rec.effective_n !== undefined && rec.effective_n !== null
                      ? rec.effective_n
                      : typeof rec.total_questions === 'number'
                        ? rec.total_questions
                        : '—';
                  const headlines = Object.entries(rec.headline_metrics ?? {});
                  const modelLabel =
                    rec.model_short ?? rec.model_name ?? rec.model ?? null;
                  const traceModel =
                    typeof rec.model_name === 'string' && rec.model_name
                      ? rec.model_name
                      : typeof rec.model === 'string' && rec.model
                        ? rec.model
                        : typeof rec.model_short === 'string' && rec.model_short
                          ? rec.model_short
                          : null;
                  const withheldReason =
                    rec.accuracy_withheld_reason ||
                    rec.error ||
                    rec.skip_reason ||
                    null;
                  const isCwe = rec.status === 'completed_with_errors';
                  const judgeFailures =
                    typeof rec.judge_failures === 'number' ? rec.judge_failures : 0;
                  const statusReason =
                    typeof rec.status_reason === 'string' && rec.status_reason.trim()
                      ? rec.status_reason.trim()
                      : null;

                  return (
                    <tr
                      key={`${suiteName}-${modelLabel ?? ''}-${idx}`}
                      className="border-b border-[var(--border-hairline)]/60 font-mono"
                    >
                      <td className="py-2.5 px-3 font-semibold text-[var(--ink-primary)]">
                        <div>{suiteName}</div>
                        {modelLabel && (
                          <div className="text-[10px] text-[var(--ink-secondary)] font-normal">
                            {modelLabel}
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 px-2 text-[11px]">
                        {rec.thinking ? 'Yes' : 'No'}
                      </td>
                      <td className="py-2.5 px-2 text-right whitespace-nowrap">
                        {formatQuestionsCell(rec)}
                      </td>
                      <td className="py-2.5 px-2 text-right whitespace-nowrap">{String(effN)}</td>
                      <td className="py-2.5 px-2 text-right whitespace-nowrap">
                        {formatCorrectCell(rec)}
                      </td>
                      <td className="py-2.5 px-2 text-right whitespace-nowrap">
                        {withheld ? (
                          <span
                            className="px-1.5 py-0.5 rounded text-[11px] bg-[var(--rose-soft)] text-[var(--rose)]"
                            title={withheldReason ?? 'Score withheld'}
                          >
                            {accStr}
                          </span>
                        ) : (
                          <span
                            className={`font-semibold ${
                              isCwe ? 'text-[var(--amber)]' : 'text-[var(--emerald)]'
                            }`}
                          >
                            {accStr}
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-2 max-w-sm">
                        <div className="flex flex-wrap gap-1">
                          {isCwe && (
                            <span
                              className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]"
                              title={statusReason ?? 'Completed with errors'}
                            >
                              completed_with_errors
                            </span>
                          )}
                          {judgeFailures > 0 && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]">
                              judge_failures: {judgeFailures}
                            </span>
                          )}
                          {statusReason && statusReason !== withheldReason && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)] break-words max-w-full">
                              {statusReason}
                            </span>
                          )}
                          {rec.failed && rec.failure_kind && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--crimson-soft)] text-[var(--crimson)] break-words max-w-full">
                              {rec.failure_kind}
                            </span>
                          )}
                          {withheldReason && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--rose-soft)] text-[var(--rose)] break-words max-w-full">
                              {withheldReason}
                            </span>
                          )}
                          {rec.skip_reason && rec.skip_reason !== withheldReason && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)] break-words max-w-full">
                              {rec.skip_reason}
                            </span>
                          )}
                          {rec.error && rec.error !== withheldReason && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--crimson-soft)] text-[var(--crimson)] break-words max-w-full">
                              {rec.error}
                            </span>
                          )}
                          {rec.low_diversity && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]">
                              low_diversity
                            </span>
                          )}
                          {headlines.map(([k, v]) => (
                            <span
                              key={k}
                              className="px-1.5 py-0.5 rounded text-[10px] panel-inset text-[var(--ink-secondary)]"
                            >
                              {k}={typeof v === 'number' ? v.toFixed(2) : String(v)}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right">
                        <button
                          type="button"
                          onClick={() =>
                            setActiveTraceTarget({
                              suite: suiteName,
                              model: traceModel,
                            })
                          }
                          className="px-2 py-1 rounded text-[10px] panel-elevated hover:border-[var(--accent)] text-[var(--accent)] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Eye className="w-3 h-3" />
                          Traces
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Lazy-loaded Sample Trace Inspector */}
      {activeTraceTarget && (
        <TraceInspector
          key={`${detail.run_id}:${activeTraceTarget.suite}:${activeTraceTarget.model ?? ''}`}
          runId={detail.run_id}
          suite={activeTraceTarget.suite}
          model={activeTraceTarget.model}
          onClose={() => setActiveTraceTarget(null)}
        />
      )}

      {/* Agentic Quality (GemmaClaw) Section */}
      {qualityRecords.length > 0 && (
        <section className="panel-surface rounded-md p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-[var(--accent)] shrink-0" />
              <h2 className="text-xs font-semibold uppercase tracking-wider">
                Agentic Quality (GemmaClaw) ({qualityRecords.length})
              </h2>
            </div>
            <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
              Withheld pass rates are never coerced to 0%
            </span>
          </div>

          <div className="space-y-4">
            {qualityRecords.map((q, qIdx) => {
              const modelLabel = q.model_short ?? q.model_name ?? q.model ?? `model_${qIdx}`;
              const passRate = q.pass_rate;
              const withheld = passRate === null || passRate === undefined;
              const passRateStr =
                typeof passRate === 'number' ? `${passRate.toFixed(1)}%` : '— (withheld)';
              const scenarios = q.raw_results?.scenarios ?? [];
              const infraReq = q.infra_required_scenarios ?? [];
              const harnessErrScen = q.harness_error_scenarios ?? [];

              return (
                <div
                  key={`quality-${modelLabel}-${qIdx}`}
                  className="panel-inset rounded p-3 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="font-mono text-xs flex flex-wrap items-baseline gap-x-2 gap-y-0.5 min-w-0">
                      <span className="font-semibold text-[var(--ink-primary)] break-all">
                        {modelLabel}
                      </span>
                      {q.format && (
                        <span className="text-[var(--ink-secondary)]">({q.format})</span>
                      )}
                      {q.gemmaclaw_commit && (
                        <span className="text-[11px] text-[var(--ink-secondary)]">
                          commit {q.gemmaclaw_commit.slice(0, 10)}
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                      <span className="text-[var(--ink-secondary)]">
                        Scenarios:{' '}
                        <strong className="text-[var(--ink-primary)]">
                          {q.passed_scenarios ?? 0}/{q.total_scenarios ?? 0}
                        </strong>
                        {(q.blocked_scenarios ?? 0) > 0 &&
                          ` · ${q.blocked_scenarios} blocked`}
                        {infraReq.length > 0 && ` · ${infraReq.length} infra-req`}
                        {harnessErrScen.length > 0 &&
                          ` · ${harnessErrScen.length} harness-err`}
                      </span>
                      {!withheld && q.status === 'completed_with_errors' && (
                        <span
                          className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]"
                          title={
                            typeof q.status_reason === 'string'
                              ? q.status_reason
                              : 'Completed with errors'
                          }
                        >
                          completed_with_errors
                        </span>
                      )}
                      <span
                        className={`px-2 py-0.5 rounded font-semibold ${
                          withheld
                            ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                            : q.status === 'completed_with_errors'
                              ? 'bg-[var(--amber-soft)] text-[var(--amber)]'
                              : 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                        }`}
                        title={q.pass_rate_withheld_reason ?? q.error ?? undefined}
                      >
                        {passRateStr}
                      </span>
                    </div>
                  </div>

                  {(q.pass_rate_withheld_reason || q.error) && (
                    <div className="rounded p-2 bg-[var(--rose-soft)] text-[var(--rose)] text-[11px] font-mono break-words max-w-full">
                      {q.pass_rate_withheld_reason ?? q.error}
                    </div>
                  )}

                  {(scenarios.length > 0 ||
                    infraReq.length > 0 ||
                    harnessErrScen.length > 0) && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs border-collapse font-mono">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)]">
                            <th className="text-left py-1.5 px-2">Scenario</th>
                            <th className="text-left py-1.5 px-2">Status</th>
                            <th className="text-left py-1.5 px-2">Details</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(() => {
                            const excludedKeys = new Set<string>();
                            for (const item of [...infraReq, ...harnessErrScen]) {
                              if (item.id && item.id.trim()) excludedKeys.add(item.id.trim());
                              if (item.title && item.title.trim()) {
                                excludedKeys.add(item.title.trim());
                              }
                            }
                            return scenarios.filter((sc) => {
                              const scId = (sc as { id?: string }).id?.trim();
                              const scName = sc.name?.trim();
                              if (scId && excludedKeys.has(scId)) return false;
                              if (scName && excludedKeys.has(scName)) return false;
                              return true;
                            });
                          })().map((sc, sIdx) => {
                            const scStatus = String(sc.status ?? 'unknown').toLowerCase();
                            return (
                              <tr
                                key={`qsc-${sIdx}`}
                                className="border-b border-[var(--border-hairline)]/50"
                              >
                                <td className="py-1.5 px-2 text-[var(--ink-primary)]">
                                  {sc.name ?? `scenario_${sIdx}`}
                                </td>
                                <td className="py-1.5 px-2">
                                  <span
                                    className={`inline-block whitespace-nowrap px-1.5 py-0.5 rounded text-[10px] uppercase ${
                                      scStatus === 'pass' || scStatus === 'passed'
                                        ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                        : scStatus === 'blocked'
                                          ? 'bg-[var(--amber-soft)] text-[var(--amber)]'
                                          : 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                    }`}
                                  >
                                    {scStatus}
                                  </span>
                                </td>
                                <td className="py-1.5 px-2 text-[11px] text-[var(--ink-secondary)]">
                                  {sc.error ?? sc.details ?? '—'}
                                </td>
                              </tr>
                            );
                          })}
                          {infraReq.map((ir, iIdx) => (
                            <tr
                              key={`qir-${iIdx}`}
                              className="border-b border-[var(--border-hairline)]/50"
                            >
                              <td className="py-1.5 px-2 text-[var(--ink-primary)]">
                                {ir.title ?? ir.id ?? `infra_${iIdx}`}
                              </td>
                              <td className="py-1.5 px-2">
                                <span className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]">
                                  INFRA REQUIRED
                                </span>
                              </td>
                              <td className="py-1.5 px-2 text-[11px] text-[var(--ink-secondary)]">
                                Providers: {(ir.providers ?? []).join(', ') || 'external'}
                              </td>
                            </tr>
                          ))}
                          {harnessErrScen.map((he, hIdx) => (
                            <tr
                              key={`qhe-${hIdx}`}
                              className="border-b border-[var(--border-hairline)]/50"
                            >
                              <td className="py-1.5 px-2 text-[var(--ink-primary)]">
                                {he.title ?? he.id ?? `harness_err_${hIdx}`}
                              </td>
                              <td className="py-1.5 px-2">
                                <span className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded text-[10px] bg-[var(--crimson-soft)] text-[var(--crimson)]">
                                  HARNESS ERROR
                                </span>
                              </td>
                              <td className="py-1.5 px-2 text-[11px] text-[var(--ink-secondary)]">
                                {he.harness_errors
                                  ? Object.entries(he.harness_errors)
                                      .map(([k, v]) => `${k}×${v}`)
                                      .join(', ')
                                  : 'unscored'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Golden Set Smoke Tests Section */}
      {goldenRecords.length > 0 && (
        <section className="panel-surface rounded-md p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-[var(--accent)]" />
              <h2 className="text-xs font-semibold uppercase tracking-wider">
                Golden Set Smoke Tests ({goldenRecords.length})
              </h2>
            </div>
            <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
              Not-applicable modality cases excluded from denominator
            </span>
          </div>

          <div className="space-y-4">
            {goldenRecords.map((g, gIdx) => {
              const modelLabel = g.model_short ?? g.model ?? `golden_${gIdx}`;
              const applicable = g.applicable_tasks ?? g.total_tasks ?? 0;
              const passed = g.passed_cases ?? 0;
              const naCount = g.not_applicable_cases ?? 0;
              const status = String(g.status ?? (g.failed ? 'error' : 'unknown')).toLowerCase();
              const accPct = g.accuracy_percent;
              const accStr =
                typeof accPct === 'number' ? `${accPct.toFixed(1)}%` : '— (withheld)';
              const taskResults = Array.isArray(g.task_results) ? g.task_results : [];
              const categories = taskResults.length > 0
                ? goldenCategoryBreakdown(taskResults)
                : [];
              const badTasks = taskResults.filter(
                (t) => t.status === 'failed' || t.status === 'error',
              );
              const leakCheck = asRecord(g.chat_template_leak_check);
              const leakTokenizer =
                (leakCheck && typeof leakCheck.tokenizer_class === 'string' && leakCheck.tokenizer_class) ||
                (leakCheck && typeof leakCheck.tokenizer === 'string' && leakCheck.tokenizer) ||
                null;
              const leakFound =
                leakCheck && typeof leakCheck.chat_template_found === 'boolean'
                  ? leakCheck.chat_template_found
                  : null;
              const leakTokensCount =
                leakCheck && Array.isArray(leakCheck.tokens)
                  ? leakCheck.tokens.length
                  : null;
              const trackEntries =
                g.by_track && typeof g.by_track === 'object'
                  ? Object.entries(g.by_track).sort(([a], [b]) => a.localeCompare(b))
                  : [];
              const twinEntries =
                g.twin_diagnostics && typeof g.twin_diagnostics === 'object'
                  ? Object.entries(g.twin_diagnostics).sort(([a], [b]) => a.localeCompare(b))
                  : [];
              const isTasksCollapsed = Boolean(goldenTasksCollapsed[gIdx]);

              return (
                <div
                  key={`golden-${modelLabel}-${gIdx}`}
                  className="panel-inset rounded p-3 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <span className="font-semibold text-[var(--ink-primary)] break-all">
                        {modelLabel}
                      </span>
                      {g.requested_model && (
                        <span className="text-[11px] text-[var(--ink-secondary)] break-all">
                          served: {g.requested_model}
                        </span>
                      )}
                      {g.golden_track && (
                        <span className="px-2 py-0.5 rounded text-[10px] uppercase panel-elevated text-[var(--ink-secondary)]">
                          track: {g.golden_track}
                        </span>
                      )}
                      {leakCheck && (
                        <span
                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] border break-words max-w-full ${
                            leakFound === false
                              ? 'bg-[var(--amber-soft)] text-[var(--amber)] border-[var(--amber)]/30'
                              : 'bg-[var(--emerald-soft)] text-[var(--emerald)] border-[var(--emerald)]/30'
                          }`}
                        >
                          {leakTokenizer ?? 'Tokenizer'}
                          {leakFound !== null && ` · chat_template_found: ${String(leakFound)}`}
                          {leakTokensCount !== null &&
                            ` · ${leakTokensCount} special tokens checked`}
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[var(--ink-secondary)] tabular-nums">
                        Cases:{' '}
                        <strong className="text-[var(--ink-primary)]">
                          {passed}/{applicable}
                        </strong>
                        {naCount > 0 && ` (${naCount} N/A)`}
                      </span>
                      <span className="text-[var(--ink-secondary)] tabular-nums">{accStr}</span>
                      <span
                        className={`px-2 py-0.5 rounded font-semibold uppercase ${
                          status === 'passed'
                            ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                            : status === 'failed'
                              ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                              : 'bg-[var(--crimson-soft)] text-[var(--crimson)]'
                        }`}
                      >
                        {status === 'passed'
                          ? 'PASS'
                          : status === 'failed'
                            ? 'FAIL'
                            : 'ERROR'}
                      </span>
                    </div>
                  </div>

                  {g.error && (
                    <div className="rounded p-2 bg-[var(--crimson-soft)] text-[var(--crimson)] text-[11px] font-mono break-words max-w-full">
                      {g.error}
                    </div>
                  )}

                  {trackEntries.length > 0 && (
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                      {trackEntries.map(([trackName, stats]) => {
                        const tPassed = stats?.passed_cases ?? stats?.passed ?? 0;
                        const tApplicable =
                          stats?.applicable_tasks ?? stats?.applicable ?? 0;
                        const tNa =
                          stats?.not_applicable_cases ?? stats?.not_applicable ?? 0;
                        const tStatus = String(stats?.status ?? 'unknown').toLowerCase();
                        return (
                          <div
                            key={trackName}
                            className="inline-flex items-center gap-2 px-2.5 py-1 rounded panel-surface border border-[var(--border-hairline)]"
                          >
                            <span className="font-semibold text-[var(--ink-primary)]">
                              {trackName}
                            </span>
                            <span className="tabular-nums text-[var(--ink-secondary)]">
                              {tPassed}/{tApplicable}
                              {tNa > 0 ? ` (${tNa} N/A)` : ''}
                            </span>
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${
                                tStatus === 'passed'
                                  ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                  : tStatus === 'not_applicable'
                                    ? 'panel-elevated text-[var(--ink-secondary)]'
                                    : tStatus === 'failed'
                                      ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                      : 'bg-[var(--crimson-soft)] text-[var(--crimson)]'
                              }`}
                            >
                              {tStatus}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {twinEntries.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs border-collapse font-mono">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)]">
                            <th className="text-left py-1.5 px-2">Chat-Template Pair</th>
                            <th className="text-right py-1.5 px-2">Base</th>
                            <th className="text-right py-1.5 px-2">Twin</th>
                            <th className="text-right py-1.5 px-2">Attribution</th>
                          </tr>
                        </thead>
                        <tbody>
                          {twinEntries.map(([pairKey, diag]) => {
                            const attr = String(diag?.attribution ?? 'unknown');
                            const attrClass =
                              attr === 'pass'
                                ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                : attr === 'template_or_serving_bug'
                                  ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                  : attr === 'model_capability_failure'
                                    ? 'bg-[var(--amber-soft)] text-[var(--amber)]'
                                    : 'panel-elevated text-[var(--ink-secondary)]';
                            return (
                              <tr
                                key={pairKey}
                                className="border-b border-[var(--border-hairline)]/50"
                              >
                                <td className="py-1.5 px-2 text-[var(--ink-primary)]">
                                  {diag?.base_task_id ?? pairKey}
                                </td>
                                <td className="py-1.5 px-2 text-right text-[var(--ink-secondary)]">
                                  {diag?.base_status ?? '—'}
                                </td>
                                <td className="py-1.5 px-2 text-right text-[var(--ink-secondary)]">
                                  {diag?.twin_status ?? '—'}
                                </td>
                                <td className="py-1.5 px-2 text-right">
                                  <span
                                    className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${attrClass}`}
                                  >
                                    {attr}
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {categories.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs border-collapse font-mono">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)]">
                            <th className="text-left py-1.5 px-2">Category</th>
                            <th className="text-right py-1.5 px-2">Passed / Applicable</th>
                            <th className="text-right py-1.5 px-2">N/A</th>
                            <th className="text-right py-1.5 px-2">Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {categories.map((cat) => (
                            <tr
                              key={cat.category}
                              className="border-b border-[var(--border-hairline)]/50"
                            >
                              <td className="py-1.5 px-2 text-[var(--ink-primary)]">
                                {cat.category}
                              </td>
                              <td className="py-1.5 px-2 text-right tabular-nums">
                                {cat.passed}/{cat.applicable}
                              </td>
                              <td className="py-1.5 px-2 text-right text-[var(--ink-secondary)] tabular-nums">
                                {cat.na}
                              </td>
                              <td className="py-1.5 px-2 text-right">
                                <span
                                  className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${
                                    cat.status === 'passed'
                                      ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                      : cat.status === 'not_applicable'
                                        ? 'panel-elevated text-[var(--ink-secondary)]'
                                        : cat.status === 'failed'
                                          ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                          : 'bg-[var(--crimson-soft)] text-[var(--crimson)]'
                                  }`}
                                >
                                  {cat.status}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {badTasks.length > 0 && (
                    <div className="space-y-1">
                      {badTasks.map((t, tIdx) => (
                        <div
                          key={`${t.task_id ?? 'task'}-${tIdx}`}
                          className="rounded p-2 bg-[var(--rose-soft)] text-[var(--rose)] text-[11px] font-mono break-words max-w-full"
                        >
                          <strong>{(t.status ?? 'fail').toUpperCase()}</strong>{' '}
                          {t.task_id ?? `task_${tIdx}`}: {t.details ?? 'no detail'}
                        </div>
                      ))}
                    </div>
                  )}

                  {taskResults.length > 0 && (
                    <div className="panel-surface rounded border border-[var(--border-hairline)] overflow-hidden">
                      <button
                        type="button"
                        onClick={() => toggleGoldenTasksTable(gIdx)}
                        aria-expanded={!isTasksCollapsed}
                        className="w-full px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-left text-xs font-mono hover:bg-[var(--bg-elevated)]/40 cursor-pointer"
                      >
                        <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
                          {isTasksCollapsed ? (
                            <ChevronRight className="w-3.5 h-3.5 text-[var(--accent)]" />
                          ) : (
                            <ChevronDown className="w-3.5 h-3.5 text-[var(--accent)]" />
                          )}
                          Task Results ({taskResults.length} tasks)
                        </span>
                        <span className="text-[11px] text-[var(--ink-secondary)]">
                          Click any row to inspect prompt, response, tool calls & sampling
                        </span>
                      </button>

                      {!isTasksCollapsed && (
                        <div className="overflow-x-auto border-t border-[var(--border-hairline)]">
                          <table className="w-full text-xs border-collapse font-mono">
                            <thead>
                              <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/30">
                                <th className="w-7 py-1.5 px-2" aria-label="Expand" />
                                <th className="text-left py-1.5 px-2">task_id</th>
                                <th className="text-left py-1.5 px-2">title</th>
                                <th className="text-left py-1.5 px-2">track</th>
                                <th className="text-left py-1.5 px-2">category</th>
                                <th className="text-left py-1.5 px-2">match_type</th>
                                <th className="text-left py-1.5 px-2">status</th>
                                <th className="text-left py-1.5 px-2">details</th>
                              </tr>
                            </thead>
                            <tbody>
                              {taskResults.map((t, tIdx) => {
                                const taskId = t.task_id ?? `task_${tIdx}`;
                                const taskKey = `${gIdx}:${taskId}:${tIdx}`;
                                const isExpanded = Boolean(expandedGoldenTaskKeys[taskKey]);
                                const tStatus = String(t.status ?? 'unknown').toLowerCase();
                                const toolCalls = Array.isArray(t.tool_calls) ? t.tool_calls : [];
                                const sampling = asRecord(t.sampling);
                                const responseText =
                                  typeof t.response_text === 'string' ? t.response_text : '';
                                const catalogTask: GoldenTaskItem | undefined =
                                  catalog?.golden_tasks.find((gt) => gt.id === taskId);
                                const promptMessages: GoldenTaskMessage[] = Array.isArray(
                                  catalogTask?.messages,
                                )
                                  ? catalogTask.messages
                                  : [];
                                const taskTools: unknown[] = Array.isArray(catalogTask?.tools)
                                  ? catalogTask.tools
                                  : [];
                                const goldenVersions = extractGoldenCaseVersions(
                                  detail.metadata ?? null,
                                );
                                const recordedVersion = goldenVersions[taskId] ?? null;
                                const catalogVersion = catalogTask?.version ?? null;
                                const versionMismatch = Boolean(
                                  recordedVersion &&
                                    catalogVersion &&
                                    recordedVersion !== catalogVersion,
                                );

                                return (
                                  <Fragment key={taskKey}>
                                    <tr
                                      onClick={() => toggleGoldenTask(taskKey)}
                                      className="border-b border-[var(--border-hairline)]/50 hover:bg-[var(--bg-elevated)]/35 cursor-pointer"
                                    >
                                      <td className="py-1.5 px-2 text-center">
                                        <button
                                          type="button"
                                          onClick={(e) => {
                                            e.stopPropagation();
                                            toggleGoldenTask(taskKey);
                                          }}
                                          aria-expanded={isExpanded}
                                          aria-label={`Toggle details for ${taskId}`}
                                          className="p-0.5 rounded text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
                                        >
                                          {isExpanded ? (
                                            <ChevronDown className="w-3.5 h-3.5" />
                                          ) : (
                                            <ChevronRight className="w-3.5 h-3.5" />
                                          )}
                                        </button>
                                      </td>
                                      <td className="py-1.5 px-2 font-semibold text-[var(--ink-primary)] whitespace-nowrap">
                                        {taskId}
                                      </td>
                                      <td className="py-1.5 px-2 text-[var(--ink-primary)]">
                                        {t.title ?? '—'}
                                      </td>
                                      <td className="py-1.5 px-2 text-[var(--ink-secondary)] whitespace-nowrap">
                                        {t.track ?? catalogTask?.track ?? 'capability'}
                                      </td>
                                      <td className="py-1.5 px-2 text-[var(--ink-secondary)] whitespace-nowrap">
                                        {t.category ?? '—'}
                                      </td>
                                      <td className="py-1.5 px-2 text-[var(--ink-secondary)] whitespace-nowrap">
                                        {t.match_type ?? '—'}
                                      </td>
                                      <td className="py-1.5 px-2 whitespace-nowrap">
                                        <span
                                          className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${
                                            tStatus === 'passed'
                                              ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                              : tStatus === 'not_applicable'
                                                ? 'panel-elevated text-[var(--ink-secondary)]'
                                                : tStatus === 'failed'
                                                  ? 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                                  : 'bg-[var(--crimson-soft)] text-[var(--crimson)]'
                                          }`}
                                        >
                                          {tStatus}
                                        </span>
                                      </td>
                                      <td className="py-1.5 px-2 text-[11px] text-[var(--ink-secondary)] max-w-sm break-words">
                                        {t.details ?? '—'}
                                      </td>
                                    </tr>

                                    {isExpanded && (
                                      <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-inset)]/60">
                                        <td colSpan={8} className="p-3 space-y-2.5">
                                          <div className="flex flex-wrap items-center gap-2 text-[11px]">
                                            <span className="text-[10px] uppercase text-[var(--ink-secondary)]">
                                              sampling
                                            </span>
                                            <span className="px-2 py-0.5 rounded panel-surface border border-[var(--border-hairline)] tabular-nums">
                                              temperature:{' '}
                                              {sampling && sampling.temperature !== undefined
                                                ? String(sampling.temperature)
                                                : '—'}
                                            </span>
                                            <span className="px-2 py-0.5 rounded panel-surface border border-[var(--border-hairline)] tabular-nums">
                                              max_tokens:{' '}
                                              {sampling && sampling.max_tokens !== undefined
                                                ? String(sampling.max_tokens)
                                                : '—'}
                                            </span>
                                            {typeof t.chat_template_tokens_checked === 'number' && (
                                              <span className="px-2 py-0.5 rounded panel-surface border border-[var(--border-hairline)] tabular-nums">
                                                chat_template_tokens_checked:{' '}
                                                {t.chat_template_tokens_checked}
                                              </span>
                                            )}
                                          </div>

                                          {promptMessages.length > 0 && (
                                            <div className="space-y-1.5">
                                              <div className="flex flex-wrap items-center justify-between gap-2">
                                                <span className="text-[10px] uppercase text-[var(--ink-secondary)]">
                                                  prompt ({promptMessages.length}{' '}
                                                  {promptMessages.length === 1 ? 'turn' : 'turns'})
                                                </span>
                                                <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                                                  {catalogVersion && (
                                                    <span className="px-1.5 py-0.5 rounded panel-surface border border-[var(--border-hairline)] text-[var(--ink-secondary)] tabular-nums">
                                                      case v{catalogVersion}
                                                    </span>
                                                  )}
                                                  {versionMismatch && (
                                                    <span className="px-1.5 py-0.5 rounded bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30">
                                                      Run used v{recordedVersion} (catalog is v
                                                      {catalogVersion})
                                                    </span>
                                                  )}
                                                </div>
                                              </div>
                                              <div className="space-y-1.5">
                                                {promptMessages.map((msg, mIdx) => {
                                                  const rendered = formatMessageContent(
                                                    msg.content,
                                                  );
                                                  const msgTools = Array.isArray(msg.tool_calls)
                                                    ? msg.tool_calls
                                                    : [];
                                                  return (
                                                    <div
                                                      key={`${taskKey}-msg-${mIdx}`}
                                                      className="panel-surface rounded p-2.5 border border-[var(--border-hairline)] space-y-1"
                                                    >
                                                      <div className="flex items-center gap-1.5 text-[10px] uppercase">
                                                        <span className="px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--accent)] font-semibold">
                                                          {msg.role}
                                                        </span>
                                                        {msg.name && (
                                                          <span className="text-[var(--ink-secondary)]">
                                                            {msg.name}
                                                          </span>
                                                        )}
                                                      </div>
                                                      {rendered && (
                                                        <pre className="text-[11px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere] overflow-x-auto text-[var(--ink-primary)] max-h-56 overflow-y-auto">
                                                          {rendered}
                                                        </pre>
                                                      )}
                                                      {msgTools.length > 0 && (
                                                        <pre className="text-[11px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere] overflow-x-auto text-[var(--ink-secondary)] max-h-40 overflow-y-auto">
                                                          {JSON.stringify(msgTools, null, 2)}
                                                        </pre>
                                                      )}
                                                    </div>
                                                  );
                                                })}
                                              </div>
                                            </div>
                                          )}

                                          {taskTools.length > 0 && (
                                            <div className="space-y-1">
                                              <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
                                                provided_tools ({taskTools.length})
                                              </div>
                                              <pre className="text-[11px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere] overflow-x-auto panel-surface rounded p-2.5 border border-[var(--border-hairline)] text-[var(--ink-secondary)] max-h-48 overflow-y-auto">
                                                {JSON.stringify(taskTools, null, 2)}
                                              </pre>
                                            </div>
                                          )}

                                          <div className="space-y-1">
                                            <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
                                              response_text
                                            </div>
                                            <pre className="text-[11px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere] overflow-x-auto panel-surface rounded p-2.5 border border-[var(--border-hairline)] text-[var(--ink-primary)] max-h-64 overflow-y-auto">
                                              {responseText || '(empty)'}
                                            </pre>
                                          </div>

                                          {toolCalls.length > 0 && (
                                            <div className="space-y-1">
                                              <div className="text-[10px] uppercase text-[var(--ink-secondary)]">
                                                tool_calls ({toolCalls.length})
                                              </div>
                                              <pre className="text-[11px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere] overflow-x-auto panel-surface rounded p-2.5 border border-[var(--border-hairline)] text-[var(--ink-primary)] max-h-64 overflow-y-auto">
                                                {JSON.stringify(toolCalls, null, 2)}
                                              </pre>
                                            </div>
                                          )}
                                        </td>
                                      </tr>
                                    )}
                                  </Fragment>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Speculative Decoding & MTP Results */}
      {specdecRecords.length > 0 && (
        <section className="panel-surface rounded-md p-4 space-y-4">
          <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider">
              Speculative Decoding &amp; MTP ({specdecRecords.length})
            </h2>
          </div>
          {specdecRecords.map((rec, idx) => {
            const cfg = (rec.specdec_config ?? {}) as Record<string, unknown>;
            const sweepRuns = Array.isArray(rec.runs)
              ? (rec.runs as Array<Record<string, unknown>>)
              : [];
            const rawPtIdx = selectedSpecdecPt[idx] ?? 0;
            const activePtIdx =
              sweepRuns.length > 0 && rawPtIdx >= 0 && rawPtIdx < sweepRuns.length
                ? rawPtIdx
                : 0;
            const activeRun = sweepRuns.length > 1 ? sweepRuns[activePtIdx] : null;
            const overall = (
              (activeRun?.overall ?? rec.overall) ?? {}
            ) as Record<string, unknown>;
            const baselineOverall = (
              ((activeRun ? activeRun.baseline : rec.baseline) as
                | Record<string, unknown>
                | null
                | undefined)?.overall ?? null
            ) as Record<string, unknown> | null;
            const speedup = (
              (activeRun ? activeRun.speedup : rec.speedup) ?? null
            ) as Record<string, unknown> | null;
            const perPos = (overall.per_pos_acceptance_rate_pct ?? {}) as Record<string, number>;
            const perCat = (
              (activeRun?.per_category ?? rec.per_category) ?? {}
            ) as Record<string, Record<string, unknown>>;
            const posEntries = Object.entries(perPos).sort((a, b) => Number(a[0]) - Number(b[0]));
            const catEntries = Object.entries(perCat);
            const activeDraftLen = activeRun ? activeRun.draft_length : cfg.draft_length;
            const activeConc = activeRun ? activeRun.concurrency : cfg.concurrency;
            const gv = (
              rec.golden_verification && typeof rec.golden_verification === 'object'
                ? rec.golden_verification
                : null
            ) as Record<string, unknown> | null;
            const gvStatus = gv ? String(gv.status ?? 'unknown').toLowerCase() : null;
            const gvPassed = gv ? (gv.passed_cases ?? gv.passed) : null;
            const gvTotal = gv ? (gv.applicable_tasks ?? gv.total) : null;
            const gvFailed = gv ? (gv.failed_cases ?? gv.failed) : null;
            const gvAcc = gv ? (gv.accuracy_percent ?? gv.pass_rate) : null;
            const gvErrors = gv ? (gv.error_cases ?? 0) : 0;
            const gvNa = gv ? (gv.not_applicable_cases ?? 0) : 0;
            const gvHarnessErrors =
              gv && Array.isArray(gv.harness_errors)
                ? gv.harness_errors.map(String)
                : [];
            return (
              <div key={`specdec-${idx}`} className="panel-inset rounded p-3 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                  <span className="font-semibold text-[var(--ink-primary)] break-all">
                    {String(rec.model ?? 'model')}
                  </span>
                  <span className="text-[var(--ink-secondary)] break-words max-w-full">
                    alg: {String(cfg.algorithm ?? 'baseline')} | draft_len:{' '}
                    {activeDraftLen != null ? String(activeDraftLen) : '-'} | dataset:{' '}
                    {String(cfg.dataset ?? '-')} | concurrency: {String(activeConc ?? 1)}
                    {sweepRuns.length > 1 ? ` | ${sweepRuns.length} sweep points` : ''}
                  </span>
                </div>
                {gv && (
                  <div
                    className={`rounded p-2.5 border text-xs font-mono space-y-1 ${
                      gvStatus === 'passed'
                        ? 'bg-[var(--emerald-soft)]/50 border-[var(--emerald)]/30'
                        : gvStatus === 'error'
                          ? 'bg-[var(--crimson-soft)] border-[var(--crimson)]/30'
                          : 'bg-[var(--rose-soft)] border-[var(--rose)]/30'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-[var(--ink-primary)]">
                        Golden Set Verification
                        {cfg.draft_length != null
                          ? ` (draft_len=${String(cfg.draft_length)})`
                          : ''}
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-[var(--ink-secondary)] tabular-nums">
                          {gvPassed != null && gvTotal != null
                            ? `${String(gvPassed)}/${String(gvTotal)} passed`
                            : 'no count'}
                          {typeof gvAcc === 'number' ? ` (${gvAcc.toFixed(2)}%)` : ''}
                          {typeof gvFailed === 'number' && gvFailed > 0
                            ? ` | ${gvFailed} failed`
                            : ''}
                          {typeof gvErrors === 'number' && gvErrors > 0
                            ? ` | ${gvErrors} error`
                            : ''}
                          {typeof gvNa === 'number' && gvNa > 0 ? ` | ${gvNa} N/A` : ''}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold uppercase ${
                            gvStatus === 'passed'
                              ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                              : gvStatus === 'error'
                                ? 'bg-[var(--crimson-soft)] text-[var(--crimson)]'
                                : 'bg-[var(--rose-soft)] text-[var(--rose)]'
                          }`}
                        >
                          {gvStatus}
                        </span>
                      </div>
                    </div>
                    {gvHarnessErrors.length > 0 && (
                      <div className="text-[11px] text-[var(--crimson)] break-words max-w-full">
                        {gvHarnessErrors.join('; ')}
                      </div>
                    )}
                  </div>
                )}
                {speedup && baselineOverall && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                    <div className="panel-surface rounded p-2">
                      <div className="text-[10px] text-[var(--ink-secondary)]">Paired Speedup (tok/s)</div>
                      <div className="text-sm font-semibold text-[var(--emerald)]">
                        {typeof speedup.output_tok_s_speedup === 'number'
                          ? `${speedup.output_tok_s_speedup.toFixed(2)}x`
                          : '-'}
                      </div>
                    </div>
                    <div className="panel-surface rounded p-2">
                      <div className="text-[10px] text-[var(--ink-secondary)]">Baseline Output tok/s</div>
                      <div className="text-sm font-semibold text-[var(--ink-primary)]">
                        {typeof baselineOverall.output_tok_s === 'number'
                          ? baselineOverall.output_tok_s.toFixed(2)
                          : '-'}
                      </div>
                    </div>
                    <div className="panel-surface rounded p-2">
                      <div className="text-[10px] text-[var(--ink-secondary)]">TPOT P50 Speedup</div>
                      <div className="text-sm font-semibold text-[var(--emerald)]">
                        {typeof speedup.tpot_p50_speedup === 'number'
                          ? `${speedup.tpot_p50_speedup.toFixed(2)}x`
                          : '-'}
                      </div>
                    </div>
                    <div className="panel-surface rounded p-2">
                      <div className="text-[10px] text-[var(--ink-secondary)]">E2E P50 Speedup</div>
                      <div className="text-sm font-semibold text-[var(--emerald)]">
                        {typeof speedup.e2e_p50_speedup === 'number'
                          ? `${speedup.e2e_p50_speedup.toFixed(2)}x`
                          : '-'}
                      </div>
                    </div>
                  </div>
                )}
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 text-xs font-mono">
                  <div className="panel-surface rounded p-2 min-w-0">
                    <div className="text-[10px] text-[var(--ink-secondary)]">Output tok/s</div>
                    <div className="text-sm font-semibold text-[var(--ink-primary)]">
                      {typeof overall.output_tok_s === 'number'
                        ? overall.output_tok_s.toFixed(2)
                        : '-'}
                    </div>
                  </div>
                  <div className="panel-surface rounded p-2 min-w-0">
                    <div className="text-[10px] text-[var(--ink-secondary)]">Mean tau (tok/step)</div>
                    <div className="text-sm font-semibold text-[var(--accent)]">
                      {typeof overall.mean_acceptance_length === 'number'
                        ? overall.mean_acceptance_length.toFixed(3)
                        : '-'}
                    </div>
                  </div>
                  <div className="panel-surface rounded p-2 min-w-0">
                    <div className="text-[10px] text-[var(--ink-secondary)]">Draft Accept Rate</div>
                    <div className="text-sm font-semibold text-[var(--ink-primary)]">
                      {typeof overall.draft_acceptance_rate_pct === 'number'
                        ? `${overall.draft_acceptance_rate_pct.toFixed(1)}%`
                        : '-'}
                    </div>
                  </div>
                  <div className="panel-surface rounded p-2 min-w-0">
                    <div className="text-[10px] text-[var(--ink-secondary)]">TTFT P50 / P95</div>
                    <div className="text-sm font-semibold text-[var(--ink-primary)]">
                      {typeof overall.ttft_p50_ms === 'number'
                        ? `${overall.ttft_p50_ms.toFixed(1)} / ${typeof overall.ttft_p95_ms === 'number' ? overall.ttft_p95_ms.toFixed(1) : '-'} ms`
                        : '-'}
                    </div>
                  </div>
                  <div className="panel-surface rounded p-2 min-w-0">
                    <div className="text-[10px] text-[var(--ink-secondary)]">TPOT P50 / P95</div>
                    <div className="text-sm font-semibold text-[var(--ink-primary)]">
                      {typeof overall.tpot_p50_ms === 'number'
                        ? `${overall.tpot_p50_ms.toFixed(2)} / ${typeof overall.tpot_p95_ms === 'number' ? overall.tpot_p95_ms.toFixed(2) : '-'} ms`
                        : '-'}
                    </div>
                  </div>
                </div>
                {sweepRuns.length > 1 && (
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
                        Sweep Points ({sweepRuns.length}) - showing point {activePtIdx + 1} (click a row to inspect)
                      </div>
                      <select
                        aria-label="Select SpecDec sweep point"
                        value={activePtIdx}
                        onChange={(e) => {
                          const next = Number(e.target.value);
                          setSelectedSpecdecPt((prev) => ({ ...prev, [idx]: next }));
                        }}
                        className="input-instrument px-2 py-0.5 rounded text-[10px] font-mono"
                      >
                        {sweepRuns.map((sr, sIdx) => (
                          <option key={`sd-opt-${sIdx}`} value={sIdx}>
                            #{sIdx + 1}: g={sr.draft_length != null ? String(sr.draft_length) : '-'}, c={String(sr.concurrency ?? 1)}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px] font-mono">
                        <thead>
                          <tr className="text-left text-[var(--ink-secondary)] border-b border-[var(--border-hairline)]">
                            <th className="py-1 pr-2">Draft Len</th>
                            <th className="py-1 px-2 text-right">Conc</th>
                            <th className="py-1 px-2 text-right">Base tok/s</th>
                            <th className="py-1 px-2 text-right">Spec tok/s</th>
                            <th className="py-1 px-2 text-right">Speedup</th>
                            <th className="py-1 px-2 text-right">Mean tau</th>
                            <th className="py-1 px-2 text-right">Accept %</th>
                            <th className="py-1 px-2 text-right">TTFT P50</th>
                            <th className="py-1 pl-2 text-right">TPOT P50</th>
                          </tr>
                        </thead>
                        <tbody>
                          {sweepRuns.map((sr, sIdx) => {
                            const sov = (sr.overall ?? {}) as Record<string, unknown>;
                            const sbov = (
                              (sr.baseline as Record<string, unknown> | null | undefined)
                                ?.overall ?? null
                            ) as Record<string, unknown> | null;
                            const ssp = (sr.speedup ?? null) as Record<string, unknown> | null;
                            return (
                              <tr
                                key={`sd-pt-${sIdx}`}
                                aria-selected={sIdx === activePtIdx}
                                onClick={() =>
                                  setSelectedSpecdecPt((prev) => ({ ...prev, [idx]: sIdx }))
                                }
                                className={`border-b border-[var(--border-hairline)]/40 tabular-nums cursor-pointer ${
                                  sIdx === activePtIdx
                                    ? 'bg-[var(--accent)]/15 font-semibold'
                                    : 'hover:bg-[var(--bg-elevated)]/60'
                                }`}
                              >
                                <td className="py-1 pr-2">
                                  {sr.draft_length != null ? String(sr.draft_length) : '-'}
                                </td>
                                <td className="py-1 px-2 text-right">
                                  {String(sr.concurrency ?? '-')}
                                </td>
                                <td className="py-1 px-2 text-right">
                                  {sbov && typeof sbov.output_tok_s === 'number'
                                    ? sbov.output_tok_s.toFixed(2)
                                    : '-'}
                                </td>
                                <td className="py-1 px-2 text-right">
                                  {typeof sov.output_tok_s === 'number'
                                    ? sov.output_tok_s.toFixed(2)
                                    : '-'}
                                </td>
                                <td className="py-1 px-2 text-right text-[var(--emerald)]">
                                  {ssp && typeof ssp.output_tok_s_speedup === 'number'
                                    ? `${ssp.output_tok_s_speedup.toFixed(2)}x`
                                    : '-'}
                                </td>
                                <td className="py-1 px-2 text-right">
                                  {typeof sov.mean_acceptance_length === 'number'
                                    ? sov.mean_acceptance_length.toFixed(3)
                                    : '-'}
                                </td>
                                <td className="py-1 px-2 text-right">
                                  {typeof sov.draft_acceptance_rate_pct === 'number'
                                    ? `${sov.draft_acceptance_rate_pct.toFixed(1)}%`
                                    : '-'}
                                </td>
                                <td className="py-1 px-2 text-right">
                                  {typeof sov.ttft_p50_ms === 'number'
                                    ? `${sov.ttft_p50_ms.toFixed(1)} ms`
                                    : '-'}
                                </td>
                                <td className="py-1 pl-2 text-right">
                                  {typeof sov.tpot_p50_ms === 'number'
                                    ? `${sov.tpot_p50_ms.toFixed(2)} ms`
                                    : '-'}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
                {posEntries.length > 0 && (
                  <div className="space-y-1">
                    <div className="text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
                      Per-Position Acceptance Decay
                    </div>
                    <div className="space-y-1">
                      {posEntries.map(([pos, pct]) => (
                        <div key={pos} className="flex items-center gap-2 text-[11px] font-mono">
                          <span className="w-12 text-[var(--ink-secondary)] shrink-0">pos {pos}</span>
                          <div className="flex-1 h-2 rounded bg-[var(--bg-elevated)] overflow-hidden">
                            <div
                              className="h-full bg-[var(--accent)]"
                              style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                            />
                          </div>
                          <span className="w-14 text-right shrink-0">{pct.toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {catEntries.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px] font-mono">
                      <thead>
                        <tr className="text-left text-[var(--ink-secondary)] border-b border-[var(--border-hairline)]">
                          <th className="py-1 pr-2">Category</th>
                          <th className="py-1 px-2 text-right">Turns</th>
                          <th className="py-1 px-2 text-right">Out tok/s</th>
                          <th className="py-1 px-2 text-right">TTFT P50 (ms)</th>
                          <th className="py-1 pl-2 text-right">TPOT P50 (ms)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {catEntries.map(([cat, stats]) => (
                          <tr
                            key={cat}
                            className="border-b border-[var(--border-hairline)]/40"
                          >
                            <td className="py-1 pr-2">{cat}</td>
                            <td className="py-1 px-2 text-right">{String(stats.num_turns ?? '-')}</td>
                            <td className="py-1 px-2 text-right">
                              {typeof stats.output_tok_s === 'number'
                                ? stats.output_tok_s.toFixed(2)
                                : '-'}
                            </td>
                            <td className="py-1 px-2 text-right">
                              {typeof stats.ttft_p50_ms === 'number'
                                ? stats.ttft_p50_ms.toFixed(1)
                                : '-'}
                            </td>
                            <td className="py-1 pl-2 text-right">
                              {typeof stats.tpot_p50_ms === 'number'
                                ? stats.tpot_p50_ms.toFixed(2)
                                : '-'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            );
          })}
        </section>
      )}

      {/* Performance & Stress Charts */}
      <PerfCharts records={allRecords} maxCvPercentThreshold={maxCvThreshold} />

      {/* Failures Section */}
      {failureRecords.length > 0 && (
        <section className="panel-surface rounded-md p-4 space-y-2 border-[var(--rose)]/40">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--rose)]">
            <ShieldAlert className="w-4 h-4" />
            <span>Recorded Failures ({failureRecords.length})</span>
          </div>
          <div className="space-y-1.5">
            {failureRecords.map((f, i) => (
              <div
                key={`fail-${i}`}
                className="panel-inset rounded p-2.5 text-[11px] font-mono text-[var(--rose)] break-words max-w-full"
              >
                {String(f.eval_name ?? f.benchmark_type ?? 'task')}:{' '}
                {String(f.error ?? f.accuracy_withheld_reason ?? 'failed')}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Artifacts Download & Inline Viewer */}
      <section className="panel-surface rounded-md p-4 space-y-3">
        <div className="flex items-center gap-2 border-b border-[var(--border-hairline)] pb-2">
          <FileCode2 className="w-4 h-4 text-[var(--accent)]" />
          <h3 className="text-xs font-semibold uppercase tracking-wider">
            Run Artifacts ({detail.files.length})
          </h3>
        </div>
        {detail.files.length === 0 ? (
          <div className="text-xs font-mono text-[var(--ink-secondary)]">
            No artifact files listed.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {detail.files.map((relPath) => {
              const isViewing = artifactViewer?.path === relPath;
              return (
                <div
                  key={relPath}
                  className={`panel-inset rounded px-3 py-2 flex items-center justify-between gap-2 text-xs font-mono ${
                    isViewing ? 'border border-[var(--accent)]' : ''
                  }`}
                >
                  <span className="truncate min-w-0" title={relPath}>
                    {relPath}
                  </span>
                  {detail.local_path ? (
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => handleViewArtifact(relPath)}
                        className="px-2 py-0.5 rounded panel-elevated hover:border-[var(--accent)] text-[var(--accent)] inline-flex items-center gap-1 text-[11px] cursor-pointer"
                      >
                        <Eye className="w-3 h-3" />
                        <span>{isViewing ? 'Viewing' : 'View'}</span>
                      </button>
                      <a
                        href={buildDownloadUrl(detail.run_id, relPath)}
                        download
                        className="text-[var(--accent)] hover:underline inline-flex items-center gap-1 shrink-0 text-[11px]"
                      >
                        <Download className="w-3 h-3" />
                        Save
                      </a>
                    </div>
                  ) : (
                    <span className="text-[10px] text-[var(--ink-muted)] shrink-0">GCS</span>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {artifactViewer && (
          <div className="panel-inset rounded p-3 space-y-2.5 border border-[var(--border-hairline)]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2 text-xs font-mono">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <span className="font-semibold text-[var(--ink-primary)] break-all">
                  {artifactViewer.path}
                </span>
                {artifactViewer.preview?.prettyPrintedJson && (
                  <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--accent-soft)] text-[var(--accent)]">
                    JSON formatted
                  </span>
                )}
                {artifactViewer.preview?.totalBytes !== null &&
                  artifactViewer.preview?.totalBytes !== undefined && (
                    <span className="text-[11px] text-[var(--ink-secondary)] tabular-nums">
                      {(artifactViewer.preview.totalBytes / 1024).toFixed(1)} KB
                    </span>
                  )}
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <a
                  href={buildDownloadUrl(detail.run_id, artifactViewer.path)}
                  download
                  className="px-2 py-1 rounded text-[11px] panel-elevated hover:border-[var(--border-strong)] text-[var(--accent)] inline-flex items-center gap-1"
                >
                  <Download className="w-3 h-3" />
                  Save
                </a>
                {artifactViewer.preview && (
                  <button
                    type="button"
                    onClick={handleCopyArtifact}
                    className="px-2 py-1 rounded text-[11px] panel-elevated hover:border-[var(--border-strong)] text-[var(--ink-primary)] inline-flex items-center gap-1 cursor-pointer"
                  >
                    {copiedArtifact ? (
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
                )}
                <button
                  type="button"
                  onClick={handleCloseArtifactViewer}
                  aria-label="Close artifact viewer"
                  className="p-1 rounded panel-elevated text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {artifactViewer.preview?.truncated && (
              <div className="rounded p-2 bg-[var(--amber-soft)] border border-[var(--amber)]/30 text-[11px] font-mono text-[var(--amber)]">
                Preview truncated at 256 KB. Click Save to download the full file.
              </div>
            )}

            {artifactViewer.loading && (
              <div className="py-6 text-center text-xs font-mono text-[var(--ink-secondary)]">
                Loading {artifactViewer.path}…
              </div>
            )}

            {artifactViewer.error && (
              <div className="rounded p-3 bg-[var(--crimson-soft)] text-[var(--crimson)] text-xs font-mono break-words max-w-full">
                {artifactViewer.error}
              </div>
            )}

            {!artifactViewer.loading && !artifactViewer.error && artifactViewer.preview && (
              <pre className="text-[11px] font-mono whitespace-pre-wrap break-words panel-surface rounded p-3 border border-[var(--border-hairline)] text-[var(--ink-primary)] max-h-[520px] overflow-y-auto">
                {artifactViewer.preview.content || '(empty file)'}
              </pre>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
