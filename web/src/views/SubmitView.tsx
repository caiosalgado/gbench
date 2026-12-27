import { useEffect, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Cpu,
  FlaskConical,
  Globe,
  Layers,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type {
  BenchmarkMode,
  CampaignName,
  CapabilitiesResponse,
  CatalogResponse,
  DatasetName,
  GoldenTrack,
  HardwareResponse,
  JobSpec,
  JobSummary,
  PresetName,
  StressCertifyMode,
} from '../types/gbench';
import { CliPreviewRail } from '../components/CliPreviewRail';
import { FieldHelp } from '../components/FieldHelp';
import { SuitePicker } from '../components/SuitePicker';
import { buildAutoTags, defaultMaxOutputTokens } from '../utils/cliPreview';

interface SubmitViewProps {
  spec: JobSpec;
  onChange: (next: JobSpec) => void;
  catalog: CatalogResponse | null;
  capabilities?: CapabilitiesResponse | null;
  hardwareData: HardwareResponse | null;
  onEnqueued: (job: JobSummary) => void;
  onOpenRun?: (runId: string) => void;
  onOpenQueue?: () => void;
}

const MODE_CARDS: Array<{
  id: BenchmarkMode;
  title: string;
  subtitle: string;
  icon: typeof Activity;
}> = [
  {
    id: 'performance',
    title: 'Performance & Stress',
    subtitle: 'Serving latency, offline throughput & open-loop SLO sweeps',
    icon: Activity,
  },
  {
    id: 'evals',
    title: 'Public Evals',
    subtitle: '9-pillar accuracy, coding, agentic, safety, pretraining & audio suites',
    icon: FlaskConical,
  },
  {
    id: 'golden',
    title: 'Golden Set',
    subtitle: 'Deterministic CI regression verification (exit 0 / exit 1)',
    icon: ShieldCheck,
  },
  {
    id: 'quality',
    title: 'Agentic Quality',
    subtitle: 'GemmaClaw end-to-end tool-use & reasoning scenarios',
    icon: Sparkles,
  },
  {
    id: 'specdec',
    title: 'SpecDec & MTP',
    subtitle: 'Acceptance length (tau), acceptance curve, and decode speedup',
    icon: Activity,
  },
];

const CAMPAIGN_LIST: CampaignName[] = [
  'chat-like',
  'agentic',
  'prefill-heavy',
  'decode-heavy',
  'mixed',
  'long-decode',
];

function parseIntList(raw: string): number[] | null {
  const nums = raw
    .split(/[\s,]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .map(Number)
    .filter((n) => Number.isInteger(n) && n >= 1);
  return nums.length > 0 ? nums : null;
}

function parseTokenList(raw: string): string[] {
  return raw
    .split(/[\n,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function computeManagedEvalRequirements(
  spec: JobSpec,
  catalog: CatalogResponse | null,
  managedCompute: boolean,
  isRemote: boolean,
): { requiresEvalConcurrency: boolean; requiresSandboxes: boolean } {
  if (!managedCompute || isRemote) {
    return { requiresEvalConcurrency: false, requiresSandboxes: false };
  }
  if (spec.mode !== 'evals' && !spec.evals_only && spec.evals.length === 0) {
    return { requiresEvalConcurrency: false, requiresSandboxes: false };
  }
  const tokens = spec.evals
    .flatMap((item) => String(item).split(','))
    .map((s) => s.trim())
    .filter(Boolean);
  if (tokens.length === 0) {
    const active = spec.mode === 'evals' || spec.evals_only;
    return { requiresEvalConcurrency: active, requiresSandboxes: active };
  }

  let requiresEvalConcurrency = false;
  let requiresSandboxes = false;
  const suites = catalog?.suites ?? [];
  const suiteByName = new Map(suites.map((s) => [s.name, s]));
  const metaLists: Record<string, string[] | undefined> = {
    pt: catalog?.pt_suites,
    safety: catalog?.safety_suites,
    audio: catalog?.audio_suites,
  };

  for (const token of tokens) {
    if (token === 'all') {
      requiresSandboxes = true;
      const allSuites = suites.filter((s) => !s.named_only);
      if (allSuites.length === 0 || allSuites.some((s) => !s.sandboxed)) {
        requiresEvalConcurrency = true;
      }
      continue;
    }
    if (token in metaLists) {
      const members = metaLists[token];
      if (!members || members.length === 0) {
        requiresEvalConcurrency = true;
        continue;
      }
      for (const member of members) {
        const meta = suiteByName.get(member);
        if (!meta) {
          requiresEvalConcurrency = true;
        } else if (meta.sandboxed) {
          requiresSandboxes = true;
        } else {
          requiresEvalConcurrency = true;
        }
      }
      continue;
    }
    const suite = suiteByName.get(token);
    if (!suite) {
      requiresEvalConcurrency = true;
    } else if (suite.sandboxed) {
      requiresSandboxes = true;
    } else {
      requiresEvalConcurrency = true;
    }
  }

  return { requiresEvalConcurrency, requiresSandboxes };
}

export function SubmitView({
  spec,
  onChange,
  catalog,
  capabilities,
  hardwareData,
  onEnqueued,
  onOpenRun,
  onOpenQueue,
}: SubmitViewProps) {
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [numGpusDraft, setNumGpusDraft] = useState<string | null>(null);
  const [modelsText, setModelsText] = useState(() => spec.models.join(', '));
  const [tagsText, setTagsText] = useState(() => spec.tags.join(', '));
  const [userEditedTags, setUserEditedTags] = useState(() => spec.tags.length > 0);
  const [batchText, setBatchText] = useState(() =>
    spec.batch_sizes ? spec.batch_sizes.join(', ') : '',
  );
  const [inLenText, setInLenText] = useState(() =>
    spec.input_lengths ? spec.input_lengths.join(', ') : '',
  );
  const [outLenText, setOutLenText] = useState(() =>
    spec.output_lengths ? spec.output_lengths.join(', ') : '',
  );
  const [scenariosText, setScenariosText] = useState(() => spec.scenarios.join(', '));
  const [draftLengthText, setDraftLengthText] = useState(() =>
    Array.isArray(spec.draft_length)
      ? spec.draft_length.join(' ')
      : spec.draft_length != null
        ? String(spec.draft_length)
        : '3',
  );
  const [specdecConcText, setSpecdecConcText] = useState(() =>
    Array.isArray(spec.specdec_concurrency)
      ? spec.specdec_concurrency.join(' ')
      : spec.specdec_concurrency != null
        ? String(spec.specdec_concurrency)
        : '1',
  );

  const hw = hardwareData?.hardware;
  const leasedGpuUuids = new Set(
    (hardwareData?.leases ?? []).flatMap((l) => l.gpu_uuids),
  );
  const idleGpus = (hw?.gpu_inventory ?? []).filter(
    (g) => g.idle && !leasedGpuUuids.has(g.uuid),
  );
  const isRemote = Boolean(spec.remote_endpoint !== null && spec.remote_endpoint !== undefined);
  const remoteOnly = Boolean(capabilities?.features?.remote_only);
  const managedCompute = Boolean(capabilities?.features?.managed_compute) && !remoteOnly;
  const showServersInput = managedCompute && !isRemote && spec.mode === 'evals';
  const { requiresEvalConcurrency, requiresSandboxes } = computeManagedEvalRequirements(
    spec,
    catalog,
    managedCompute,
    isRemote,
  );
  const localServing = capabilities?.features?.local_serving;
  const canUseLocalVllm =
    !remoteOnly &&
    (managedCompute ||
      (localServing !== undefined ? localServing : (hw?.gpu_inventory?.length ?? 1) > 0));
  const localServingReason =
    capabilities?.features?.local_serving_reason ??
    'No local GPUs or vLLM engine detected on this host. Use Remote Endpoint mode.';
  const hasShard = Boolean(spec.shard && spec.shard.trim().length > 0);
  const hasParallelOrSmoke = spec.smoke || (spec.parallel_suites ?? 1) > 1;
  const goldenTasks = catalog?.golden_tasks ?? [];
  const goldenTrack: GoldenTrack = spec.golden_track ?? 'all';
  const filteredGoldenTasks =
    goldenTrack === 'all'
      ? goldenTasks
      : goldenTasks.filter((t) => (t.track ?? 'capability') === goldenTrack);
  const goldenCapabilityCount = goldenTasks.filter(
    (t) => (t.track ?? 'capability') === 'capability',
  ).length;
  const goldenApiContractCount = goldenTasks.filter(
    (t) => (t.track ?? 'capability') === 'api_contract',
  ).length;
  const computeProfiles = capabilities?.compute_profiles ?? [];

  const autoTags = buildAutoTags(hw, isRemote, spec.remote_endpoint);
  const autoTagsKey = autoTags.join(', ');
  const currentTagsKey = spec.tags.join(', ');

  useEffect(() => {
    if (!hw || userEditedTags) return;
    if (capabilities != null && !canUseLocalVllm && !isRemote) return;
    if (currentTagsKey === autoTagsKey && tagsText === autoTagsKey) return;
    setTagsText(autoTagsKey);
    onChange({ ...spec, tags: autoTags });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hw, autoTagsKey, userEditedTags, capabilities, canUseLocalVllm, isRemote]);

  useEffect(() => {
    if (capabilities == null) return;
    if (!canUseLocalVllm && !isRemote) {
      setTargetType(true, '');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [capabilities, canUseLocalVllm, isRemote]);

  function resetAutoTags() {
    setUserEditedTags(false);
    if (!hw) {
      setTagsText('');
      onChange({ ...spec, tags: [] });
      return;
    }
    const nextTags = buildAutoTags(hw, isRemote, spec.remote_endpoint);
    setTagsText(nextTags.join(', '));
    onChange({ ...spec, tags: nextTags });
  }

  function setMode(mode: BenchmarkMode) {
    onChange({
      ...spec,
      mode,
      evals_only: mode === 'evals',
      golden_only: mode === 'golden',
      quality_only: mode === 'quality',
    });
  }

  function setTargetType(remote: boolean, defaultEndpoint = 'http://127.0.0.1:8000/v1') {
    if (remote) {
      if (isRemote) return;
      const effDefault = canUseLocalVllm ? defaultEndpoint : '';
      const nextEndpoint = spec.remote_endpoint || effDefault;
      const nextTags =
        hw && !userEditedTags ? buildAutoTags(hw, true, nextEndpoint) : spec.tags;
      if (hw && !userEditedTags) {
        setTagsText(nextTags.join(', '));
      }
      onChange({
        ...spec,
        remote_endpoint: nextEndpoint,
        tokenizer: spec.tokenizer || spec.models[0] || '',
        tool_call_parser: null,
        reasoning_parser: null,
        vllm_serve_args: null,
        gpus: null,
        throughput_only: false,
        eval_max_soft_tokens: null,
        tags: nextTags,
      });
    } else {
      const nextTags =
        hw && !userEditedTags ? buildAutoTags(hw, false, null) : spec.tags;
      if (hw && !userEditedTags) {
        setTagsText(nextTags.join(', '));
      }
      onChange({
        ...spec,
        remote_endpoint: null,
        tokenizer: null,
        served_model_id: null,
        tokenizer_trust_remote_code: false,
        timeout: null,
        mm_probe_timeout: null,
        smoke: false,
        parallel_suites: null,
        num_gpus: spec.num_gpus ?? hw?.recommended.num_gpus ?? 1,
        tags: nextTags,
      });
    }
  }

  function toggleGpuSelection(uuid: string) {
    const current = spec.gpus ?? [];
    const next = current.includes(uuid)
      ? current.filter((u) => u !== uuid)
      : [...current, uuid];
    const nextCount = next.length > 0 ? next.length : spec.num_gpus;
    const nextTp =
      nextCount != null &&
      spec.tensor_parallel != null &&
      (nextCount % spec.tensor_parallel !== 0 || spec.tensor_parallel > nextCount)
        ? null
        : spec.tensor_parallel;
    onChange({
      ...spec,
      gpus: next.length > 0 ? next : null,
      num_gpus: nextCount,
      tensor_parallel: nextTp,
    });
  }

  function selectAllIdleGpus() {
    if (idleGpus.length === 0) return;
    const uuids = idleGpus.map((g) => g.uuid);
    const nextTp =
      spec.tensor_parallel != null &&
      (uuids.length % spec.tensor_parallel !== 0 || spec.tensor_parallel > uuids.length)
        ? null
        : spec.tensor_parallel;
    onChange({
      ...spec,
      gpus: uuids,
      num_gpus: uuids.length,
      tensor_parallel: nextTp,
    });
  }

  function clearGpuPinning() {
    onChange({ ...spec, gpus: null });
  }

  function toggleCampaign(c: CampaignName) {
    const exists = spec.campaigns.includes(c);
    const next = exists
      ? spec.campaigns.filter((x) => x !== c)
      : [...spec.campaigns, c];
    onChange({
      ...spec,
      campaigns: next,
      input_lengths: next.length > 0 ? null : spec.input_lengths,
      output_lengths: next.length > 0 ? null : spec.output_lengths,
    });
    if (next.length > 0) {
      setInLenText('');
      setOutLenText('');
    }
  }

  function selectAllCampaigns() {
    onChange({
      ...spec,
      campaigns: [...CAMPAIGN_LIST],
      input_lengths: null,
      output_lengths: null,
    });
    setInLenText('');
    setOutLenText('');
  }

  function deselectAllCampaigns() {
    onChange({ ...spec, campaigns: [] });
  }

  function setGoldenTrack(track: GoldenTrack) {
    const allowedIds = new Set(
      track === 'all'
        ? goldenTasks.map((t) => t.id)
        : goldenTasks
            .filter((t) => (t.track ?? 'capability') === track)
            .map((t) => t.id),
    );
    const nextTasks = spec.golden_tasks.filter((id) => allowedIds.has(id));
    onChange({ ...spec, golden_track: track, golden_tasks: nextTasks });
  }

  function toggleGoldenTask(taskId: string) {
    const exists = spec.golden_tasks.includes(taskId);
    const next = exists
      ? spec.golden_tasks.filter((id) => id !== taskId)
      : [...spec.golden_tasks, taskId];
    onChange({ ...spec, golden_tasks: next });
  }

  function selectAllGoldenTasks() {
    onChange({ ...spec, golden_tasks: filteredGoldenTasks.map((t) => t.id) });
  }

  function deselectAllGoldenTasks() {
    onChange({ ...spec, golden_tasks: [] });
  }

  return (
    <div className="space-y-5">
      {/* Intent-first Mode Switcher */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-3">
        {MODE_CARDS.map((card) => {
          const Icon = card.icon;
          const active = spec.mode === card.id;
          return (
            <button
              key={card.id}
              type="button"
              onClick={() => setMode(card.id)}
              className={`text-left p-3.5 rounded-md border transition-colors cursor-pointer ${
                active
                  ? 'bg-[var(--accent-soft)] border-[var(--accent)] text-[var(--ink-primary)]'
                  : 'panel-surface hover:border-[var(--border-strong)] text-[var(--ink-secondary)]'
              }`}
            >
              <div className="flex items-center gap-2 mb-1">
                <Icon
                  className={`w-4 h-4 shrink-0 ${
                    active ? 'text-[var(--accent)]' : 'text-[var(--ink-secondary)]'
                  }`}
                />
                <span className="text-xs font-semibold text-[var(--ink-primary)]">
                  {card.title}
                </span>
              </div>
              <p className="text-[11px] leading-snug text-[var(--ink-secondary)]">
                {card.subtitle}
              </p>
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left 8 cols: 3-tier progressive disclosure */}
        <div className="lg:col-span-8 min-w-0 space-y-5">
          {/* Tier 1: Target & Hardware */}
          <section className="panel-surface rounded-md p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-3">
              <div className="flex items-center gap-2">
                <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] shrink-0">
                  TIER 1
                </span>
                <h2 className="text-xs font-semibold uppercase tracking-wider">
                  Target &amp; Hardware Topology
                </h2>
              </div>

              <div className="inline-flex rounded panel-inset p-0.5">
                <button
                  type="button"
                  disabled={!canUseLocalVllm}
                  title={!canUseLocalVllm ? localServingReason : undefined}
                  onClick={() => {
                    if (canUseLocalVllm) setTargetType(false);
                  }}
                  className={`px-3 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 border ${
                    !canUseLocalVllm
                      ? 'text-[var(--ink-muted)] border-transparent opacity-50 cursor-not-allowed'
                      : !isRemote
                        ? 'bg-[var(--bg-elevated)] text-[var(--ink-primary)] border-[var(--border-strong)] cursor-pointer'
                        : 'text-[var(--ink-secondary)] border-transparent cursor-pointer'
                  }`}
                >
                  <Cpu className="w-3.5 h-3.5" />
                  Local vLLM
                </button>
                <button
                  type="button"
                  onClick={() => setTargetType(true)}
                  className={`px-3 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 border cursor-pointer ${
                    isRemote
                      ? 'bg-[var(--bg-elevated)] text-[var(--ink-primary)] border-[var(--border-strong)]'
                      : 'text-[var(--ink-secondary)] border-transparent'
                  }`}
                >
                  <Globe className="w-3.5 h-3.5" />
                  Remote Endpoint
                </button>
              </div>
            </div>

            {!canUseLocalVllm && (
              <div className="rounded px-3 py-2 panel-inset border border-[var(--border-hairline)] text-[11px] font-mono text-[var(--ink-secondary)] break-words">
                Remote-only host: {localServingReason}
              </div>
            )}

            <div>
              <div className="flex items-center gap-1.5 mb-1">
                <label className="text-[11px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                  Model ID(s) / Checkpoint Path (--models)
                </label>
                <FieldHelp
                  title="--models"
                  text="HuggingFace model IDs (e.g. google/gemma-4-31B-it) or local checkpoint directories. With --remote-endpoint, the model ID served by that endpoint (enriched from --tokenizer)."
                />
              </div>
              <input
                type="text"
                value={modelsText}
                onChange={(e) => {
                  const val = e.target.value;
                  setModelsText(val);
                  onChange({ ...spec, models: parseTokenList(val) });
                }}
                placeholder="google/gemma-4-E4B-it, /path/to/checkpoint"
                className="input-instrument w-full px-3 py-2 rounded text-xs font-mono"
              />
            </div>

            {computeProfiles.length > 0 && (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <label className="text-[11px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                      Compute Profile
                    </label>
                    <FieldHelp
                      title="Compute Profile"
                      text="Managed or external compute target supplied by the active server plugin."
                    />
                  </div>
                  {spec.compute_profile && (
                    <button
                      type="button"
                      onClick={() => onChange({ ...spec, compute_profile: null })}
                      className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
                    >
                      Clear Profile
                    </button>
                  )}
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {computeProfiles.map((profile) => {
                    const selected = spec.compute_profile === profile.id;
                    const hwSpecs = [
                      profile.gpu_type,
                      profile.gpus_per_node != null
                        ? `${profile.gpus_per_node} GPU${profile.gpus_per_node === 1 ? '' : 's'}`
                        : null,
                      profile.region,
                    ]
                      .filter(Boolean)
                      .join(' · ');
                    return (
                      <button
                        key={profile.id}
                        type="button"
                        disabled={!profile.available}
                        onClick={() =>
                          onChange({
                            ...spec,
                            compute_profile: selected ? null : profile.id,
                          })
                        }
                        className={`min-w-0 text-left p-2.5 rounded border text-[11px] transition-colors ${
                          !profile.available
                            ? 'panel-inset opacity-60 cursor-not-allowed'
                            : selected
                              ? 'bg-[var(--accent-soft)] border-[var(--accent)] cursor-pointer'
                              : 'panel-inset hover:border-[var(--border-strong)] cursor-pointer'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold text-[var(--ink-primary)] truncate">
                            {profile.label}
                          </span>
                          {!profile.available && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30 shrink-0 max-w-[55%] truncate">
                              {profile.reason || 'Unavailable'}
                            </span>
                          )}
                        </div>
                        {hwSpecs && (
                          <div className="text-[10px] font-mono text-[var(--ink-secondary)] mt-0.5">
                            {hwSpecs}
                          </div>
                        )}
                        {profile.description && (
                          <p className="text-[10px] text-[var(--ink-secondary)] mt-1 leading-snug">
                            {profile.description}
                          </p>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {!isRemote ? (
              <div className="space-y-4">
                {hw && hw.gpu_inventory.length > 0 && (
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[var(--ink-secondary)]">
                      <div className="flex items-center gap-1.5">
                        <span>Detected Local GPUs (click to pin --gpus)</span>
                        <FieldHelp
                          title="--gpus"
                          text="Pin specific GPU UUIDs/indices for the local vLLM server. Leaving unpinned lets gbench automatically pick idle GPUs (>=80% memory free) via CUDA_VISIBLE_DEVICES."
                        />
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {idleGpus.length > 1 && (
                          <button
                            type="button"
                            onClick={selectAllIdleGpus}
                            className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] text-[var(--ink-primary)] cursor-pointer"
                          >
                            Select All Idle ({idleGpus.length})
                          </button>
                        )}
                        {(idleGpus.length > 1 || (spec.gpus?.length ?? 0) > 0) && (
                          <button
                            type="button"
                            onClick={clearGpuPinning}
                            disabled={(spec.gpus?.length ?? 0) === 0}
                            className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-45 cursor-pointer"
                          >
                            Clear Pinning (Auto)
                          </button>
                        )}
                        {hw.recommended.reasons.num_gpus && (
                          <span
                            className="text-[var(--ink-secondary)]"
                            title={hw.recommended.reasons.num_gpus}
                          >
                            Idle cap: {hw.recommended.num_gpus ?? '-'} GPU(s)
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {hw.gpu_inventory.map((gpu) => {
                        const selected = Boolean(spec.gpus?.includes(gpu.uuid));
                        const leased = leasedGpuUuids.has(gpu.uuid);
                        return (
                          <button
                            key={gpu.uuid}
                            type="button"
                            onClick={() => toggleGpuSelection(gpu.uuid)}
                            className={`text-left p-2.5 rounded border text-[11px] font-mono transition-colors cursor-pointer ${
                              selected
                                ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                                : 'panel-inset hover:border-[var(--border-strong)]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-[var(--ink-primary)] truncate">
                                GPU {gpu.index}
                                {gpu.gpu_name ? ` · ${gpu.gpu_name}` : ''} · {gpu.uuid.slice(0, 14)}
                              </span>
                              <span
                                className={`px-1.5 py-0.5 rounded text-[10px] shrink-0 ${
                                  leased
                                    ? 'bg-[var(--amber-soft)] text-[var(--amber)]'
                                    : gpu.idle
                                      ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                      : 'bg-[var(--rose-soft)] text-[var(--rose)]'
                                }`}
                              >
                                {leased ? 'LEASED' : gpu.idle ? 'IDLE' : `BUSY (${gpu.pids.length})`}
                              </span>
                            </div>
                            <div className="text-[var(--ink-secondary)] mt-1">
                              {gpu.free_gb.toFixed(1)} GB free / {gpu.total_gb.toFixed(1)} GB total
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div
                  className={`grid gap-3 items-end ${
                    showServersInput
                      ? 'grid-cols-2 sm:grid-cols-3 xl:grid-cols-5'
                      : 'grid-cols-2 sm:grid-cols-4'
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        {spec.preflight
                          ? '--num-gpus'
                          : managedCompute
                            ? '--num-gpus (per server) *'
                            : '--num-gpus *'}
                      </label>
                      <FieldHelp
                        title="--num-gpus"
                        text="Required for local runs (not used with --remote-endpoint or --preflight). Number of GPUs allocated to the vLLM server gbench launches (performance, evals, Golden Set, quality, or SpecDec)."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      value={
                        numGpusDraft !== null
                          ? numGpusDraft
                          : spec.num_gpus != null
                            ? String(spec.num_gpus)
                            : ''
                      }
                      onFocus={() =>
                        setNumGpusDraft(spec.num_gpus != null ? String(spec.num_gpus) : '')
                      }
                      onChange={(e) => {
                        const raw = e.target.value;
                        setNumGpusDraft(raw);
                        if (raw.trim() !== '') {
                          const n = Math.trunc(Number(raw));
                          if (Number.isFinite(n) && n >= 1 && n <= 64) {
                            onChange({ ...spec, num_gpus: n });
                          }
                        }
                      }}
                      onBlur={() => {
                        const raw = (numGpusDraft ?? '').trim();
                        const parsed = raw === '' ? 1 : Math.trunc(Number(raw));
                        const clamped = Number.isFinite(parsed)
                          ? Math.min(64, Math.max(1, parsed))
                          : 1;
                        setNumGpusDraft(null);
                        onChange({ ...spec, num_gpus: clamped });
                      }}
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  {showServersInput && (
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label
                          htmlFor="num-servers-input"
                          className="text-[11px] font-mono text-[var(--ink-secondary)]"
                        >
                          Servers
                        </label>
                        <FieldHelp
                          title="Servers (num_servers)"
                          text="Number of managed vLLM server replicas to provision for evals. Total GPUs = Servers x --num-gpus."
                        />
                      </div>
                      <input
                        id="num-servers-input"
                        type="number"
                        min={1}
                        max={64}
                        placeholder="1"
                        value={spec.num_servers ?? ''}
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === '') {
                            onChange({ ...spec, num_servers: null });
                            return;
                          }
                          const n = Math.trunc(Number(raw));
                          if (Number.isFinite(n)) {
                            onChange({
                              ...spec,
                              num_servers: Math.min(64, Math.max(1, n)),
                            });
                          }
                        }}
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                  )}
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --tensor-parallel
                      </label>
                      <FieldHelp
                        title="--tensor-parallel"
                        text="vLLM tensor-parallel size (1, 2, 4, 8, or 16). Must divide --num-gpus; remaining GPUs become data-parallel replicas (--data-parallel-size). Defaults to --num-gpus."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      max={16}
                      placeholder="auto"
                      value={spec.tensor_parallel ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          tensor_parallel: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --max-model-len
                      </label>
                      <FieldHelp
                        title="--max-model-len"
                        text="Served vLLM context window. Performance defaults to 4096 (or campaign size); evals/quality use the model's native window. Set -1 to let vLLM fit to GPU memory. Positive values must exceed --max-output-tokens by at least 256."
                      />
                    </div>
                    <input
                      type="number"
                      placeholder="auto / -1"
                      value={spec.max_model_len ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          max_model_len: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --gpu-memory-util
                      </label>
                      <FieldHelp
                        title="--gpu-memory-utilization"
                        text="Fraction of GPU VRAM reserved by the vLLM server (0.0 to 1.0, default 0.90)."
                      />
                    </div>
                    <input
                      type="number"
                      step={0.05}
                      min={0.1}
                      max={1.0}
                      placeholder="0.90"
                      value={spec.gpu_memory_utilization ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          gpu_memory_utilization: e.target.value
                            ? Number(e.target.value)
                            : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>

                {showServersInput && spec.num_gpus != null && spec.num_gpus > 0 && (() => {
                  const effServers = spec.num_servers ?? 1;
                  const gpusPerServer = spec.num_gpus;
                  const totalGpus = effServers * gpusPerServer;
                  return (
                    <div
                      role="status"
                      aria-live="polite"
                      className="text-[11px] font-mono text-[var(--ink-secondary)] tabular-nums"
                    >
                      {effServers} {effServers === 1 ? 'server' : 'servers'} × {gpusPerServer}{' '}
                      {gpusPerServer === 1 ? 'GPU' : 'GPUs'} ={' '}
                      <span className="font-semibold text-[var(--ink-primary)]">
                        {totalGpus} {totalGpus === 1 ? 'GPU' : 'GPUs'} total
                      </span>
                    </div>
                  );
                })()}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --tool-call-parser
                      </label>
                      <FieldHelp
                        title="--tool-call-parser"
                        text="vLLM tool-call parser name (passes --enable-auto-tool-choice --tool-call-parser NAME). Required for local runs of tool-calling evals, quality (GemmaClaw), Golden Set tool tasks, or --specdec-verify-golden (exempt for --preflight)."
                      />
                    </div>
                    <input
                      type="text"
                      placeholder="e.g. gemma4, hermes, llama3_json"
                      value={spec.tool_call_parser ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          tool_call_parser: e.target.value.trim() || null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --reasoning-parser
                      </label>
                      <FieldHelp
                        title="--reasoning-parser"
                        text="vLLM reasoning parser name so --eval-thinking separates reasoning from final answer. Required for local --eval-thinking eval/quality runs (pass 'none' if the model has no reasoning parser; exempt for --preflight), and forwarded to managed SpecDec servers when set."
                      />
                    </div>
                    <input
                      type="text"
                      placeholder="e.g. gemma4, deepseek_r1, none"
                      value={spec.reasoning_parser ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          reasoning_parser: e.target.value.trim() || null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --remote-endpoint * (HTTP/HTTPS)
                      </label>
                      <FieldHelp
                        title="--remote-endpoint"
                        text="Remote OpenAI-compatible HTTP(S) endpoint URL (normalized to end in /v1). Cloud metadata IPs and embedded credentials are blocked."
                      />
                    </div>
                    <input
                      type="url"
                      value={spec.remote_endpoint ?? ''}
                      onChange={(e) =>
                        onChange({ ...spec, remote_endpoint: e.target.value.trim() })
                      }
                      placeholder={
                        canUseLocalVllm
                          ? 'http://127.0.0.1:8000/v1'
                          : 'https://your-vllm-endpoint/v1'
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --tokenizer * (HF ID or local path)
                      </label>
                      <FieldHelp
                        title="--tokenizer"
                        text="Required in --remote-endpoint mode (since no local model weights are loaded). Used to build prompts, count tokens, and check chat-template integrity."
                      />
                    </div>
                    <input
                      type="text"
                      value={spec.tokenizer ?? ''}
                      onChange={(e) =>
                        onChange({ ...spec, tokenizer: e.target.value.trim() || null })
                      }
                      placeholder="google/gemma-4-E4B-it"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --served-model-id (optional)
                      </label>
                      <FieldHelp
                        title="--served-model-id"
                        text="Model identifier served by /v1/models on the remote endpoint when it differs from --models. Applies only with --remote-endpoint."
                      />
                    </div>
                    <input
                      type="text"
                      value={spec.served_model_id ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          served_model_id: e.target.value.trim() || null,
                        })
                      }
                      placeholder="auto-detect from /v1/models"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Tier 2: Mode Matrix */}
          <section className="panel-surface rounded-md p-4 space-y-4">
            <div className="flex items-center gap-2 border-b border-[var(--border-hairline)] pb-3">
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] shrink-0">
                TIER 2
              </span>
              <h2 className="text-xs font-semibold uppercase tracking-wider">
                {spec.mode === 'performance' && 'Performance Campaigns & Stress SLOs'}
                {spec.mode === 'evals' && 'Public Eval Suite Matrix & Budget'}
                {spec.mode === 'golden' && 'Golden Set Regression Tasks'}
                {spec.mode === 'quality' && 'Agentic Quality (GemmaClaw) Scenarios'}
                {spec.mode === 'specdec' && 'Speculative Decoding & MTP Benchmark'}
              </h2>
            </div>

            {spec.mode === 'performance' && (
              <div className="space-y-4">
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <div className="flex items-center gap-1.5 text-[11px] font-mono text-[var(--ink-secondary)]">
                      <span>Workload Campaigns (--campaign) — live SLO defaults</span>
                      <FieldHelp
                        title="--campaign"
                        text="Workload profiles (chat-like, agentic, prefill-heavy, decode-heavy, mixed, long-decode) with per-campaign TTFT and ITL SLOs. Mutually exclusive with --personal, --input-lengths, and --output-lengths."
                      />
                      {spec.personal && (
                        <span className="ml-1 text-[var(--amber)]">
                          (disabled by --personal)
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        {spec.campaigns.length}/{CAMPAIGN_LIST.length}
                      </span>
                      <button
                        type="button"
                        disabled={spec.personal}
                        onClick={selectAllCampaigns}
                        className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-45 cursor-pointer disabled:cursor-not-allowed"
                      >
                        Select All ({CAMPAIGN_LIST.length})
                      </button>
                      <button
                        type="button"
                        disabled={spec.personal || spec.campaigns.length === 0}
                        onClick={deselectAllCampaigns}
                        className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-45 cursor-pointer disabled:cursor-not-allowed"
                      >
                        Deselect All
                      </button>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2">
                    {CAMPAIGN_LIST.map((camp) => {
                      const active = spec.campaigns.includes(camp);
                      const slo = catalog?.campaigns[camp];
                      return (
                        <button
                          key={camp}
                          type="button"
                          disabled={spec.personal}
                          onClick={() => toggleCampaign(camp)}
                          className={`text-left p-2.5 rounded border transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                            active
                              ? 'bg-[var(--accent-soft)] border-[var(--accent)] text-[var(--ink-primary)]'
                              : 'panel-inset hover:border-[var(--border-strong)]'
                          }`}
                        >
                          <div className="flex items-center justify-between font-mono text-xs font-semibold">
                            <span>{camp}</span>
                            {active && (
                              <span className="text-[10px] text-[var(--accent)]">ACTIVE</span>
                            )}
                          </div>
                          {slo && (
                            <div className="text-[11px] font-mono text-[var(--ink-secondary)] mt-1">
                              TTFT ≤ {slo.ttft_ms}ms · ITL ≤ {slo.itl_ms}ms
                            </div>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --preset
                      </label>
                      <FieldHelp
                        title="--preset"
                        text="Performance matrix preset: 'default' runs the full matrix; 'quick' runs a lightweight smoke matrix."
                      />
                    </div>
                    <select
                      value={spec.preset}
                      onChange={(e) =>
                        onChange({ ...spec, preset: e.target.value as PresetName })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    >
                      <option value="default">default (full matrix)</option>
                      <option value="quick">quick (smoke matrix)</option>
                    </select>
                  </div>

                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        Modality
                      </label>
                      <FieldHelp
                        title="Modality (--text-only / --multimodal-only)"
                        text="Restrict performance benchmarks to text-only (--text-only) or multimodal-only (--multimodal-only), or run both."
                      />
                    </div>
                    <select
                      value={
                        spec.text_only ? 'text' : spec.multimodal_only ? 'mm' : 'both'
                      }
                      onChange={(e) => {
                        const v = e.target.value;
                        onChange({
                          ...spec,
                          text_only: v === 'text',
                          multimodal_only: v === 'mm',
                        });
                      }}
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    >
                      <option value="both">Text + Multimodal</option>
                      <option value="text">--text-only</option>
                      <option value="mm">--multimodal-only</option>
                    </select>
                  </div>

                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        Execution Mode
                      </label>
                      <FieldHelp
                        title="Execution Mode"
                        text="Choose which performance pillars run: Full (serving + throughput + stress), Serving + Throughput (--no-stress-test), --serving-only, --throughput-only (local vLLM only), or Stress Only (--stress-test)."
                      />
                    </div>
                    <select
                      value={
                        spec.stress_test
                          ? 'stress'
                          : spec.serving_only
                            ? 'serving'
                            : spec.throughput_only
                              ? 'throughput'
                              : spec.no_stress_test
                                ? 'serving_throughput'
                                : 'full'
                      }
                      onChange={(e) => {
                        const v = e.target.value;
                        onChange({
                          ...spec,
                          serving_only: v === 'serving',
                          throughput_only: v === 'throughput',
                          stress_test: v === 'stress',
                          no_stress_test: v === 'serving_throughput',
                        });
                      }}
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    >
                      <option value="full">Full (Serving + Throughput + Stress)</option>
                      <option value="serving_throughput">
                        Serving + Throughput (--no-stress-test)
                      </option>
                      <option value="serving">Serving Only (--serving-only)</option>
                      <option value="throughput" disabled={isRemote || spec.personal}>
                        Throughput Only (--throughput-only)
                      </option>
                      <option value="stress" disabled={spec.personal}>
                        Stress Only (--stress-test)
                      </option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --batch-sizes
                      </label>
                      <FieldHelp
                        title="--batch-sizes"
                        text="Comma-separated concurrency batch sizes to sweep in serving/throughput benchmarks (default: auto single-stream [1])."
                      />
                    </div>
                    <input
                      type="text"
                      value={batchText}
                      onChange={(e) => {
                        setBatchText(e.target.value);
                        onChange({ ...spec, batch_sizes: parseIntList(e.target.value) });
                      }}
                      placeholder="1, 8, 32"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div className="flex items-center gap-1.5 py-1.5">
                    <label className="flex items-center gap-2 text-xs cursor-pointer">
                      <input
                        type="checkbox"
                        checked={spec.eval_thinking}
                        onChange={(e) =>
                          onChange({ ...spec, eval_thinking: e.target.checked })
                        }
                        className="accent-[var(--accent)] shrink-0"
                      />
                      <span className="font-mono text-[11px]">--eval-thinking</span>
                    </label>
                    <FieldHelp
                      title="--eval-thinking"
                      text="Enable reasoning/thinking tokens in serving benchmarks by sending chat_template_kwargs.enable_thinking=true over /v1/chat/completions (including local text serving, which also forwards --reasoning-parser when set). Also supported in SpecDec mode."
                    />
                  </div>
                  <div className="flex items-center gap-1.5 py-1.5">
                    <label className="flex items-center gap-2 text-xs cursor-pointer min-w-0">
                      <input
                        type="checkbox"
                        checked={spec.personal}
                        onChange={(e) => {
                          const checked = e.target.checked;
                          onChange({
                            ...spec,
                            personal: checked,
                            ...(checked
                              ? {
                                  campaigns: [],
                                  stress_test: false,
                                  throughput_only: false,
                                }
                              : {}),
                          });
                        }}
                        className="accent-[var(--accent)] shrink-0"
                      />
                      <span className="font-mono text-[11px]">--personal (single-stream)</span>
                    </label>
                    <FieldHelp
                      title="--personal"
                      text="Personal-device mode: single-stream, serving-only with few samples and full decode (text, plus probe-gated multimodal at 1 image/request on vision-capable models); reports peak decode tok/s and TTFT. Incompatible with --campaign, --stress-test, and --throughput-only."
                    />
                  </div>
                </div>

                {spec.personal && (
                  <div className="text-[11px] font-mono text-[var(--amber)]">
                    --personal (single-stream) clears and disables --campaign, --throughput-only, and --stress-test.
                  </div>
                )}

                <div className="panel-inset rounded p-3 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[11px] font-mono font-semibold uppercase tracking-wider">
                        Open-Loop Stress Sweep &amp; Certification
                      </span>
                      <FieldHelp
                        title="Stress Sweep (--stress-test)"
                        text="Open-loop Poisson arrival-rate sweep (x2 per step until SLO fails), repeated --stress-reps times and certified via bisection probes."
                      />
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono">
                      <div className="flex items-center gap-1">
                        <label
                          className={`flex items-center gap-1.5 ${
                            spec.personal ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer'
                          }`}
                        >
                          <input
                            type="checkbox"
                            disabled={spec.personal}
                            checked={spec.stress_test}
                            onChange={(e) =>
                              onChange({
                                ...spec,
                                stress_test: e.target.checked,
                                no_stress_test: e.target.checked ? false : spec.no_stress_test,
                                ...(e.target.checked
                                  ? { serving_only: false, throughput_only: false }
                                  : {}),
                              })
                            }
                            className="accent-[var(--accent)] disabled:opacity-45 shrink-0"
                          />
                          --stress-test (stress only)
                        </label>
                        <FieldHelp
                          title="--stress-test"
                          text="Run only the open-loop Poisson stress sweep (skips static serving/throughput). Also enables Tier 3 Stress Load & Certification overrides."
                        />
                      </div>
                      <div className="flex items-center gap-1">
                        <label className="flex items-center gap-1.5 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={spec.no_stress_test}
                            onChange={(e) =>
                              onChange({
                                ...spec,
                                no_stress_test: e.target.checked,
                                stress_test: e.target.checked ? false : spec.stress_test,
                              })
                            }
                            className="accent-[var(--accent)] shrink-0"
                          />
                          --no-stress-test
                        </label>
                        <FieldHelp
                          title="--no-stress-test"
                          text="Skip the stress sweep entirely during a performance run."
                        />
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 items-end">
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                          --stress-threshold (ms)
                        </label>
                        <FieldHelp
                          title="--stress-threshold"
                          text="P99 TTFT SLO in ms for the stress QPS sweep. Defaults to the selected campaign's SLO (1000-5000 ms)."
                        />
                      </div>
                      <input
                        type="number"
                        min={1}
                        placeholder="campaign"
                        value={spec.stress_threshold ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            stress_threshold: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                      />
                    </div>
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                          --itl-slo-ms
                        </label>
                        <FieldHelp
                          title="--itl-slo-ms"
                          text="P99 inter-token latency (ITL) SLO in ms for the stress QPS sweep (default 100 ms per campaign, 200 ms without a campaign)."
                        />
                      </div>
                      <input
                        type="number"
                        min={1}
                        placeholder="campaign"
                        value={spec.itl_slo_ms ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            itl_slo_ms: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                      />
                    </div>
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                          --stress-reps
                        </label>
                        <FieldHelp
                          title="--stress-reps"
                          text="Number of bracket sweeps per stress run (default 3). Headline limit is the median repeat before certification."
                        />
                      </div>
                      <input
                        type="number"
                        min={1}
                        max={20}
                        placeholder="3"
                        value={spec.stress_reps ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            stress_reps: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                      />
                    </div>
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                          --stress-certify
                        </label>
                        <FieldHelp
                          title="--stress-certify"
                          text="Certify the stress QPS limit via >=1099-request bisection probes: 'auto' respects budget, 'always' ignores budget, 'off' leaves bracket UNCERTIFIED."
                        />
                      </div>
                      <select
                        value={spec.stress_certify ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            stress_certify: (e.target.value || null) as StressCertifyMode | null,
                          })
                        }
                        className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                      >
                        <option value="">auto (default)</option>
                        <option value="always">always</option>
                        <option value="off">off</option>
                      </select>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {spec.mode === 'evals' && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --max-output-tokens
                      </label>
                      <FieldHelp
                        title="--max-output-tokens"
                        text="Maximum generation tokens per eval response. Leave blank for the automatic default (16384 for no-think, 32768 for --eval-thinking); logprob-only suites (such as wmdp) are exempt from this headroom check. When set explicitly, it must leave >=256 tokens within --max-model-len."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      placeholder={`auto (${defaultMaxOutputTokens(spec.eval_thinking, catalog)})`}
                      value={spec.max_output_tokens ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          max_output_tokens: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --eval-limit (prompts)
                      </label>
                      <FieldHelp
                        title="--eval-limit"
                        text="Run a stratified subset of N total samples per suite (spread across settings/tabs). Leave blank to run each suite's full dataset."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      placeholder="all"
                      value={spec.eval_limit ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          eval_limit: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label
                        htmlFor="eval-concurrency-input"
                        className="text-[11px] font-mono text-[var(--ink-secondary)]"
                      >
                        {requiresEvalConcurrency ? '--eval-concurrency *' : '--eval-concurrency'}
                      </label>
                      <FieldHelp
                        title="--eval-concurrency"
                        text="Concurrent HTTP requests per eval suite (defaults to 1 or --batch-sizes[0]). Containerized suites use --sandboxes instead."
                      />
                    </div>
                    <input
                      id="eval-concurrency-input"
                      type="number"
                      min={1}
                      placeholder={requiresEvalConcurrency ? 'required' : 'auto'}
                      aria-required={requiresEvalConcurrency ? true : undefined}
                      value={spec.eval_concurrency ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          eval_concurrency: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className={`input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono${
                        requiresEvalConcurrency && spec.eval_concurrency == null
                          ? ' border-[var(--amber)]/60'
                          : ''
                      }`}
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label
                        htmlFor="sandboxes-input"
                        className="text-[11px] font-mono text-[var(--ink-secondary)]"
                      >
                        {requiresSandboxes ? '--sandboxes (Docker) *' : '--sandboxes (Docker)'}
                      </label>
                      <FieldHelp
                        title="--sandboxes"
                        text="Concurrency cap for containerized/sandboxed suites (SWE-bench, Terminal-Bench, BigCodeBench, etc.). Checked against CPU, RAM, and free Docker networks."
                      />
                    </div>
                    <input
                      id="sandboxes-input"
                      type="number"
                      min={1}
                      placeholder={
                        requiresSandboxes
                          ? hw?.recommended.sandboxes != null
                            ? `required (rec: ${hw.recommended.sandboxes})`
                            : 'required'
                          : hw?.recommended.sandboxes != null
                            ? `rec: ${hw.recommended.sandboxes}`
                            : 'auto'
                      }
                      aria-required={requiresSandboxes ? true : undefined}
                      value={spec.sandboxes ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          sandboxes: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className={`input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono${
                        requiresSandboxes && spec.sandboxes == null
                          ? ' border-[var(--amber)]/60'
                          : ''
                      }`}
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --temperature
                      </label>
                      <FieldHelp
                        title="--temperature"
                        text="Global sampling temperature override (0.0 to 2.0). By default gbench uses 1.0 with --eval-thinking and 0.0 without it."
                      />
                    </div>
                    <input
                      type="number"
                      min={0}
                      max={2}
                      step={0.1}
                      placeholder="suite default"
                      value={spec.temperature ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          temperature:
                            e.target.value !== '' ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --eval-n-shot
                      </label>
                      <FieldHelp
                        title="--eval-n-shot"
                        text="Few-shot exemplar count for mmlu (0-5), mmlu_pro (0-5), gsm8k / gsm8k_base (0-8), and pretraining suites (hellaswag, arc_easy, arc_challenge up to 25-shot, winogrande, piqa, boolq, triviaqa, nq_open, bbh). Valid when those suites, 'all', or 'pt' are selected."
                      />
                    </div>
                    <input
                      type="number"
                      min={0}
                      max={25}
                      placeholder="0"
                      value={spec.eval_n_shot ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          eval_n_shot:
                            e.target.value !== '' ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --attempt-count
                      </label>
                      <FieldHelp
                        title="--attempt-count"
                        text="Independent attempts per sample (1-64) for avg@k, pass@k, and pass^k reporting. Multiplies generation cost by k."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      placeholder="1"
                      value={spec.attempt_count ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          attempt_count: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --parallel-suites
                      </label>
                      <FieldHelp
                        title="--parallel-suites"
                        text="Run selected suites as a pool of up to N parallel suite processes. Requires --remote-endpoint and cannot be combined with --shard."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      disabled={!isRemote || hasShard}
                      placeholder={!isRemote ? 'remote only' : hasShard ? 'shard active' : '1'}
                      value={spec.parallel_suites ?? ''}
                      onChange={(e) => {
                        const nextVal = e.target.value ? Number(e.target.value) : null;
                        onChange({
                          ...spec,
                          parallel_suites: nextVal,
                          shard: nextVal && nextVal > 1 ? null : spec.shard,
                        });
                      }}
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono disabled:opacity-45"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --eval-categories (BFCL / SWE-bench Live)
                      </label>
                      <FieldHelp
                        title="--eval-categories"
                        text="Comma-separated category override for bfcl (e.g. simple_python,multi_turn_base), bfcl_v4_agentic, or swe_bench_live (lite, verified, go, etc.)."
                      />
                    </div>
                    <input
                      type="text"
                      value={spec.eval_categories ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          eval_categories: e.target.value.trim() || null,
                        })
                      }
                      placeholder="comma-separated categories"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-4 py-1.5 text-[11px] font-mono">
                    <div className="flex items-center gap-1">
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={spec.eval_thinking}
                          onChange={(e) => {
                            const nextThinking = e.target.checked;
                            const prevDefault = defaultMaxOutputTokens(spec.eval_thinking, catalog);
                            const nextDefault = defaultMaxOutputTokens(nextThinking, catalog);
                            const shouldUpdateBudget =
                              spec.max_output_tokens === prevDefault;
                            onChange({
                              ...spec,
                              eval_thinking: nextThinking,
                              max_output_tokens: shouldUpdateBudget
                                ? nextDefault
                                : spec.max_output_tokens,
                            });
                          }}
                          className="accent-[var(--accent)] shrink-0"
                        />
                        --eval-thinking
                      </label>
                      <FieldHelp
                        title="--eval-thinking"
                        text="Enable reasoning/thinking mode across eval requests (also requires --reasoning-parser on local runs)."
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={spec.preflight}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              preflight: e.target.checked,
                              smoke: e.target.checked ? false : spec.smoke,
                            })
                          }
                          className="accent-[var(--accent)] shrink-0"
                        />
                        --preflight
                      </label>
                      <FieldHelp
                        title="--preflight"
                        text="Check every selected suite's prerequisites, Docker images, disk space, and /v1/models without sending model requests."
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <label
                        className={`flex items-center gap-1.5 ${
                          !isRemote || hasShard
                            ? 'opacity-45 cursor-not-allowed'
                            : 'cursor-pointer'
                        }`}
                      >
                        <input
                          type="checkbox"
                          disabled={!isRemote || hasShard}
                          checked={spec.smoke}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              smoke: e.target.checked,
                              preflight: e.target.checked ? false : spec.preflight,
                              shard: e.target.checked ? null : spec.shard,
                            })
                          }
                          className="accent-[var(--accent)] disabled:opacity-45 shrink-0"
                        />
                        --smoke
                      </label>
                      <FieldHelp
                        title="--smoke"
                        text="Run --preflight plus 1 sample per passing suite behind a recording tap (--remote-endpoint required; incompatible with --shard and --skip-existing)."
                      />
                    </div>
                  </div>
                </div>

                {hasShard && (
                  <div className="text-[11px] font-mono text-[var(--amber)]">
                    --shard is active: --smoke and --parallel-suites &gt; 1 are disabled.
                  </div>
                )}

                {catalog ? (
                  <SuitePicker
                    catalog={catalog}
                    selectedEvals={spec.evals}
                    onChange={(next) => onChange({ ...spec, evals: next })}
                    excludeNc={spec.exclude_nc}
                    excludeGated={spec.exclude_gated}
                    excludeUndeclared={spec.exclude_undeclared}
                    onExcludeChange={(patch) => onChange({ ...spec, ...patch })}
                  />
                ) : (
                  <div className="text-xs font-mono text-[var(--ink-secondary)]">
                    Loading suite catalog…
                  </div>
                )}
              </div>
            )}

            {spec.mode === 'golden' && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs text-[var(--ink-secondary)]">
                    <span>
                      Track (<code className="font-mono">--golden-track</code>):
                    </span>
                    <FieldHelp
                      title="--golden-track"
                      text="Filter Golden Set checks by track: all (capability + api_contract), capability (model behavior and chat-template pairs), or api_contract (serving API validation, flags, streaming, usage, context)."
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        { id: 'all' as GoldenTrack, label: `All (${goldenTasks.length})` },
                        {
                          id: 'capability' as GoldenTrack,
                          label: `Capability (${goldenCapabilityCount})`,
                        },
                        {
                          id: 'api_contract' as GoldenTrack,
                          label: `API Contract (${goldenApiContractCount})`,
                        },
                      ]
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setGoldenTrack(opt.id)}
                        className={`px-2.5 py-1 rounded text-[11px] font-mono border cursor-pointer ${
                          goldenTrack === opt.id
                            ? 'bg-[var(--accent-soft)] border-[var(--accent)] text-[var(--accent)] font-semibold'
                            : 'panel-elevated border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)]'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs text-[var(--ink-secondary)]">
                    <span>
                      Select Golden Set tasks or leave 0 selected to run all tasks in the active track.
                    </span>
                    <FieldHelp
                      title="--golden-tasks"
                      text="Deterministic capability and API contract smoke tests (exit 0 pass, exit 1 failure, exit 2 harness error). Leaving 0 selected runs every task in the selected track."
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="px-2 py-0.5 rounded text-[11px] font-mono panel-inset text-[var(--ink-secondary)]">
                      {spec.golden_tasks.length === 0
                        ? `0 selected → runs ${goldenTrack === 'all' ? 'full Golden Set' : `${goldenTrack} track`} (${filteredGoldenTasks.length})`
                        : `${spec.golden_tasks.length} / ${filteredGoldenTasks.length} selected`}
                    </span>
                    <button
                      type="button"
                      disabled={filteredGoldenTasks.length === 0}
                      onClick={selectAllGoldenTasks}
                      className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-45 cursor-pointer"
                    >
                      Select All ({filteredGoldenTasks.length})
                    </button>
                    <button
                      type="button"
                      disabled={spec.golden_tasks.length === 0}
                      onClick={deselectAllGoldenTasks}
                      className="px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] disabled:opacity-45 cursor-pointer"
                    >
                      Deselect All
                    </button>
                  </div>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {filteredGoldenTasks.map((task) => {
                    const checked = spec.golden_tasks.includes(task.id);
                    const taskTrack = task.track ?? 'capability';
                    return (
                      <label
                        key={task.id}
                        className={`flex items-start gap-2.5 p-2.5 rounded border cursor-pointer ${
                          checked
                            ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                            : 'panel-inset hover:border-[var(--border-strong)]'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleGoldenTask(task.id)}
                          className="accent-[var(--accent)] mt-0.5 shrink-0"
                        />
                        <div className="min-w-0">
                          <div className="text-xs font-mono font-semibold break-all">{task.id}</div>
                          <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
                            <span
                              className={`px-1.5 py-0.5 rounded ${
                                taskTrack === 'api_contract'
                                  ? 'bg-[var(--amber-soft)] text-[var(--amber)]'
                                  : 'bg-[var(--accent-soft)] text-[var(--accent)]'
                              }`}
                            >
                              {taskTrack}
                            </span>
                            <span className="text-[var(--ink-secondary)]">{task.category}</span>
                          </div>
                          {task.description && (
                            <div className="text-[11px] text-[var(--ink-secondary)] mt-0.5 line-clamp-2">
                              {task.description}
                            </div>
                          )}
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>
            )}

            {spec.mode === 'quality' && (
              <div className="space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --scenarios (optional comma-separated)
                      </label>
                      <FieldHelp
                        title="--scenarios"
                        text="Specific GemmaClaw QA scenario IDs (e.g. memory-recall, mcp-plugin-tools-call). Leave blank to run all scenarios."
                      />
                    </div>
                    <input
                      type="text"
                      value={scenariosText}
                      onChange={(e) => {
                        setScenariosText(e.target.value);
                        onChange({ ...spec, scenarios: parseTokenList(e.target.value) });
                      }}
                      placeholder="all scenarios (leave blank)"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --gemmaclaw-commit
                      </label>
                      <FieldHelp
                        title="--gemmaclaw-commit"
                        text="Git commit SHA or branch of GemmaClaw to provision for the quality suite (defaults to the pinned reproducible commit)."
                      />
                    </div>
                    <input
                      type="text"
                      value={spec.gemmaclaw_commit ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          gemmaclaw_commit: e.target.value.trim() || null,
                        })
                      }
                      placeholder={catalog?.default_gemmaclaw_commit || 'pinned default'}
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-mono cursor-pointer">
                    <input
                      type="checkbox"
                      checked={spec.eval_thinking}
                      onChange={(e) =>
                        onChange({ ...spec, eval_thinking: e.target.checked })
                      }
                      className="accent-[var(--accent)] shrink-0"
                    />
                    --eval-thinking
                  </label>
                  <FieldHelp
                    title="--eval-thinking"
                    text="Enable reasoning/thinking mode for GemmaClaw quality scenarios (requires --reasoning-parser on local runs)."
                  />
                </div>
              </div>
            )}

            {spec.mode === 'specdec' && (
              <div className="space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-algorithm
                      </label>
                      <FieldHelp
                        title="--specdec-algorithm"
                        text="Speculative decoding method for a managed local vLLM server. Leave empty with --draft-model set to auto-detect the speculator method from vLLM (cancels if no specialized speculator matches). Leave both empty to run a non-speculative baseline."
                      />
                    </div>
                    <select
                      value={spec.specdec_algorithm ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          specdec_algorithm: (e.target.value || null) as JobSpec['specdec_algorithm'],
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    >
                      <option value="">
                        {spec.draft_model ? 'Auto-detect from draft model (vLLM)' : 'Baseline (no specdec)'}
                      </option>
                      <option value="mtp">mtp</option>
                      <option value="eagle">eagle</option>
                      <option value="eagle3">eagle3</option>
                      <option value="dflash">dflash</option>
                      <option value="dspark">dspark</option>
                      <option value="ngram">ngram</option>
                      <option value="draft_model">draft_model</option>
                    </select>
                  </div>
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --draft-model
                      </label>
                      <FieldHelp
                        title="--draft-model"
                        text="Hugging Face repo or local path for the draft or assistant checkpoint (required for eagle, eagle3, dflash, dspark, and draft_model; optional for mtp). When provided without --specdec-algorithm, vLLM auto-detects the speculator type."
                      />
                    </div>
                    <input
                      type="text"
                      value={spec.draft_model ?? ''}
                      onChange={(e) =>
                        onChange({ ...spec, draft_model: e.target.value.trim() || null })
                      }
                      placeholder="org/draft-model (e.g. assistant checkpoint)"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --draft-length
                      </label>
                      <FieldHelp
                        title="--draft-length"
                        text="Number of speculative draft tokens (gamma) proposed per step. Enter a single integer (e.g. 4) or a space/comma-separated list (e.g. 4 5) to sweep multiple gammas."
                      />
                    </div>
                    <input
                      type="text"
                      value={draftLengthText}
                      onChange={(e) => {
                        setDraftLengthText(e.target.value);
                        const parsed = parseIntList(e.target.value);
                        onChange({
                          ...spec,
                          draft_length: parsed ? (parsed.length === 1 ? parsed[0] : parsed) : null,
                        });
                      }}
                      placeholder="3 (or e.g. 4 5)"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-dataset
                      </label>
                      <FieldHelp
                        title="--specdec-dataset"
                        text="Workload prompt set: mtbench (default, 80 two-turn prompts across 8 categories), speed (nvidia/SPEED-Bench), or random (synthetic prompts at --specdec-random-isl)."
                      />
                    </div>
                    <select
                      value={spec.specdec_dataset ?? 'mtbench'}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          specdec_dataset: e.target.value as JobSpec['specdec_dataset'],
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    >
                      <option value="mtbench">mtbench (80 two-turn prompts)</option>
                      <option value="speed">speed (nvidia/SPEED-Bench)</option>
                      <option value="random">random (synthetic ISL)</option>
                    </select>
                  </div>
                  {spec.specdec_dataset === 'speed' && (
                    <div>
                      <div className="flex items-center gap-1.5 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --specdec-speed-split
                        </label>
                        <FieldHelp
                          title="--specdec-speed-split"
                          text="Split of nvidia/SPEED-Bench to run when --specdec-dataset is set to speed (default: qualitative)."
                        />
                      </div>
                      <select
                        value={spec.specdec_speed_split ?? 'qualitative'}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            specdec_speed_split: e.target.value as JobSpec['specdec_speed_split'],
                          })
                        }
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      >
                        <option value="qualitative">qualitative</option>
                        <option value="throughput_1k">throughput_1k</option>
                        <option value="throughput_2k">throughput_2k</option>
                        <option value="throughput_8k">throughput_8k</option>
                        <option value="throughput_16k">throughput_16k</option>
                        <option value="throughput_32k">throughput_32k</option>
                      </select>
                    </div>
                  )}
                  {spec.specdec_dataset === 'random' && (
                    <div>
                      <div className="flex items-center gap-1.5 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --specdec-random-isl
                        </label>
                        <FieldHelp
                          title="--specdec-random-isl"
                          text="Approximate input token length per synthetic prompt when --specdec-dataset is random (default: 1024)."
                        />
                      </div>
                      <input
                        type="number"
                        min={16}
                        value={spec.specdec_random_isl ?? 1024}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            specdec_random_isl: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                  )}
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-concurrency
                      </label>
                      <FieldHelp
                        title="--specdec-concurrency"
                        text="Concurrent conversation streams (batch size). Enter a single integer (default: 1) or a space/comma-separated list (e.g. 1 4 8) to sweep batch sizes against the same running server."
                      />
                    </div>
                    <input
                      type="text"
                      value={specdecConcText}
                      onChange={(e) => {
                        setSpecdecConcText(e.target.value);
                        const parsed = parseIntList(e.target.value);
                        onChange({
                          ...spec,
                          specdec_concurrency: parsed
                            ? parsed.length === 1
                              ? parsed[0]
                              : parsed
                            : null,
                        });
                      }}
                      placeholder="1 (or e.g. 1 4 8)"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-max-output-tokens
                      </label>
                      <FieldHelp
                        title="--specdec-max-output-tokens"
                        text="Maximum output tokens generated per turn during specdec benchmarking (default: 1024)."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      value={spec.specdec_max_output_tokens ?? 1024}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          specdec_max_output_tokens: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-limit
                      </label>
                      <FieldHelp
                        title="--specdec-limit"
                        text="Optional cap on the number of conversations to run. Leave empty to run the full dataset."
                      />
                    </div>
                    <input
                      type="number"
                      min={1}
                      value={spec.specdec_limit ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          specdec_limit: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      placeholder="all"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-warmup
                      </label>
                      <FieldHelp
                        title="--specdec-warmup"
                        text="Number of warmup requests sent before scraping vLLM /metrics and starting the timed run (default: 2)."
                      />
                    </div>
                    <input
                      type="number"
                      min={0}
                      max={64}
                      value={spec.specdec_warmup ?? 2}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          specdec_warmup: e.target.value !== '' ? Number(e.target.value) : null,
                        })
                      }
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                  <div className="sm:col-span-2">
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --specdec-dataset-path
                      </label>
                      <FieldHelp
                        title="--specdec-dataset-path"
                        text="Optional local file or directory path for mtbench or prepared SPEED-Bench .parquet or .jsonl splits."
                      />
                    </div>
                    <input
                      type="text"
                      value={spec.specdec_dataset_path ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          specdec_dataset_path: e.target.value.trim() || null,
                        })
                      }
                      placeholder="optional local parquet/jsonl dir"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1.5 mb-1">
                      <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                        --temperature
                      </label>
                      <FieldHelp
                        title="--temperature"
                        text="Optional sampling temperature override for SpecDec requests. Leave blank to use the SpecDec runner default (0.0)."
                      />
                    </div>
                    <input
                      type="number"
                      step="0.05"
                      min={0}
                      max={2}
                      value={spec.temperature ?? ''}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          temperature: e.target.value === '' ? null : Number(e.target.value),
                        })
                      }
                      placeholder="auto (0.0)"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
                  <div className="flex items-center gap-1.5">
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(spec.eval_thinking)}
                        onChange={(e) =>
                          onChange({ ...spec, eval_thinking: e.target.checked })
                        }
                        className="accent-[var(--accent)] shrink-0"
                      />
                      --eval-thinking
                    </label>
                    <FieldHelp
                      title="--eval-thinking"
                      text="Enable reasoning/thinking tokens on SpecDec requests (sends chat_template_kwargs.enable_thinking=true; set --reasoning-parser on local runs)."
                    />
                  </div>
                  <div className="flex items-center gap-1.5">
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(spec.specdec_verify_golden)}
                        onChange={(e) =>
                          onChange({ ...spec, specdec_verify_golden: e.target.checked })
                        }
                        className="accent-[var(--accent)] shrink-0"
                      />
                      --specdec-verify-golden
                    </label>
                    <FieldHelp
                      title="--specdec-verify-golden"
                      text="Run the Golden Set against the first --draft-length speculative decoding server to verify output quality (requires --tool-call-parser on local runs; a failed verdict exits 1)."
                    />
                  </div>
                  <div className="flex items-center gap-1.5">
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(spec.specdec_no_baseline)}
                        onChange={(e) =>
                          onChange({ ...spec, specdec_no_baseline: e.target.checked })
                        }
                        className="accent-[var(--accent)] shrink-0"
                      />
                      --specdec-no-baseline
                    </label>
                    <FieldHelp
                      title="--specdec-no-baseline"
                      text="Skip the paired non-speculative autoregressive baseline pass in managed vLLM mode. By default gBench runs the baseline first so wall-clock speedup is measured directly."
                    />
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Tier 3: Collapsible Mode-Aware Advanced Overrides */}
          <section className="panel-surface rounded-md overflow-hidden">
            <button
              type="button"
              onClick={() => setAdvancedOpen((o) => !o)}
              className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-[var(--bg-elevated)]/40 cursor-pointer"
            >
              <div className="flex items-center gap-2">
                <span className="px-1.5 py-0.5 rounded text-[10px] font-mono panel-elevated text-[var(--ink-secondary)] shrink-0">
                  TIER 3
                </span>
                <Layers className="w-4 h-4 text-[var(--ink-secondary)] shrink-0" />
                <span className="text-xs font-semibold uppercase tracking-wider">
                  {spec.mode === 'evals'
                    ? 'Advanced Overrides, Sharding, Tags & Private GCS Sync'
                    : 'Advanced Overrides, Tags & Private GCS Sync'}
                </span>
              </div>
              {advancedOpen ? (
                <ChevronDown className="w-4 h-4 text-[var(--ink-secondary)] shrink-0" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[var(--ink-secondary)] shrink-0" />
              )}
            </button>

            {advancedOpen && (
              <div className="p-4 pt-3 border-t border-[var(--border-hairline)] space-y-4">
                {spec.mode === 'performance' && (
                  <>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 items-end">
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --num-iterations
                          </label>
                          <FieldHelp
                            title="--num-iterations"
                            text="Measured iterations per benchmark configuration (default 3)."
                          />
                        </div>
                        <input
                          type="number"
                          min={1}
                          max={100}
                          value={spec.num_iterations ?? ''}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              num_iterations: e.target.value ? Number(e.target.value) : null,
                            })
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                        />
                      </div>
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --warmup-iterations
                          </label>
                          <FieldHelp
                            title="--warmup-iterations"
                            text="Warmup iterations run before timing each serving benchmark configuration (default 1). Offline throughput always runs 0 warmup iterations because each iteration starts a fresh vLLM engine process."
                          />
                        </div>
                        <input
                          type="number"
                          min={0}
                          max={50}
                          value={spec.warmup_iterations ?? ''}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              warmup_iterations:
                                e.target.value !== '' ? Number(e.target.value) : null,
                            })
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                        />
                      </div>
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --max-cv-percent
                          </label>
                          <FieldHelp
                            title="--max-cv-percent"
                            text="Maximum acceptable Coefficient of Variation (CV%) across iterations for repeatability validation (default 5.0%)."
                          />
                        </div>
                        <input
                          type="number"
                          min={0.1}
                          max={100}
                          step={0.5}
                          value={spec.max_cv_percent ?? ''}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              max_cv_percent: e.target.value ? Number(e.target.value) : null,
                            })
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                        />
                      </div>
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --dataset
                          </label>
                          <FieldHelp
                            title="--dataset"
                            text="Prompt data source override for performance sweeps: 'random', 'custom', or 'hf' (ShareGPT is run via --campaign chat-like)."
                          />
                        </div>
                        <select
                          value={spec.dataset ?? ''}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              dataset: (e.target.value || null) as DatasetName | null,
                            })
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                        >
                          <option value="">default</option>
                          <option value="random">random</option>
                          <option value="custom">custom</option>
                          <option value="hf">hf</option>
                        </select>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --dataset-path
                          </label>
                          <FieldHelp
                            title="--dataset-path"
                            text="Local file path or HuggingFace dataset name when --dataset is 'custom' or 'hf'."
                          />
                        </div>
                        <input
                          type="text"
                          value={spec.dataset_path ?? ''}
                          onChange={(e) =>
                            onChange({ ...spec, dataset_path: e.target.value.trim() || null })
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                        />
                      </div>
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --input-lengths
                          </label>
                          <FieldHelp
                            title="--input-lengths"
                            text="Comma-separated input prompt token lengths for throughput/serving sweeps (disabled when --campaign is active)."
                          />
                        </div>
                        <input
                          type="text"
                          disabled={spec.campaigns.length > 0}
                          value={inLenText}
                          onChange={(e) => {
                            setInLenText(e.target.value);
                            onChange({
                              ...spec,
                              input_lengths: parseIntList(e.target.value),
                            });
                          }}
                          placeholder={
                            spec.campaigns.length > 0 ? 'campaigns active' : '128, 1024'
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono disabled:opacity-45"
                        />
                      </div>
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --output-lengths
                          </label>
                          <FieldHelp
                            title="--output-lengths"
                            text="Comma-separated output generation lengths for throughput/serving sweeps (disabled when --campaign is active)."
                          />
                        </div>
                        <input
                          type="text"
                          disabled={spec.campaigns.length > 0}
                          value={outLenText}
                          onChange={(e) => {
                            setOutLenText(e.target.value);
                            onChange({
                              ...spec,
                              output_lengths: parseIntList(e.target.value),
                            });
                          }}
                          placeholder={
                            spec.campaigns.length > 0 ? 'campaigns active' : '128, 512'
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono disabled:opacity-45"
                        />
                      </div>
                    </div>

                    {spec.stress_test && (
                      <div className="panel-inset rounded p-3 space-y-2.5">
                        <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                          Stress Sweep Load &amp; Certification Overrides
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2.5 items-end">
                          <div>
                            <div className="flex items-center gap-1 mb-1">
                              <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                                --stress-client-procs
                              </label>
                              <FieldHelp
                                title="--stress-client-procs"
                                text="Worker processes for the multi-process stress load generator (default min(32, cpu_count - 1))."
                              />
                            </div>
                            <input
                              type="number"
                              min={1}
                              max={256}
                              placeholder="auto"
                              value={spec.stress_client_procs ?? ''}
                              onChange={(e) =>
                                onChange({
                                  ...spec,
                                  stress_client_procs: e.target.value
                                    ? Number(e.target.value)
                                    : null,
                                })
                              }
                              className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                            />
                          </div>
                          <div>
                            <div className="flex items-center gap-1 mb-1">
                              <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                                --stress-max-qps
                              </label>
                              <FieldHelp
                                title="--stress-max-qps"
                                text="Safety cap on the open-loop arrival-rate sweep in requests/sec (default 8192)."
                              />
                            </div>
                            <input
                              type="number"
                              min={0.01}
                              step={0.5}
                              placeholder="8192"
                              value={spec.stress_max_qps ?? ''}
                              onChange={(e) =>
                                onChange({
                                  ...spec,
                                  stress_max_qps:
                                    e.target.value !== '' ? Number(e.target.value) : null,
                                })
                              }
                              className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                            />
                          </div>
                          <div>
                            <div className="flex items-center gap-1 mb-1">
                              <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                                --stress-max-prompts
                              </label>
                              <FieldHelp
                                title="--stress-max-prompts"
                                text="Optional cap on requests sent per stress rate point."
                              />
                            </div>
                            <input
                              type="number"
                              min={1}
                              placeholder="auto"
                              value={spec.stress_max_prompts ?? ''}
                              onChange={(e) =>
                                onChange({
                                  ...spec,
                                  stress_max_prompts: e.target.value
                                    ? Number(e.target.value)
                                    : null,
                                })
                              }
                              className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                            />
                          </div>
                          <div>
                            <div className="flex items-center gap-1 mb-1">
                              <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                                --stress-min-samples
                              </label>
                              <FieldHelp
                                title="--stress-min-samples"
                                text="Minimum post-ramp requests in a bracket point's cohort (default 15)."
                              />
                            </div>
                            <input
                              type="number"
                              min={1}
                              placeholder="15"
                              value={spec.stress_min_samples ?? ''}
                              onChange={(e) =>
                                onChange({
                                  ...spec,
                                  stress_min_samples: e.target.value
                                    ? Number(e.target.value)
                                    : null,
                                })
                              }
                              className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                            />
                          </div>
                          <div>
                            <div className="flex items-center gap-1 mb-1">
                              <label className="text-[10px] font-mono text-[var(--ink-secondary)]">
                                --stress-certify-budget
                              </label>
                              <FieldHelp
                                title="--stress-certify-budget"
                                text="Minutes allowed per stress certification pass when --stress-certify=auto (default 120; 0 skips certification)."
                              />
                            </div>
                            <input
                              type="number"
                              min={0}
                              step={1}
                              placeholder="120 (min)"
                              value={spec.stress_certify_budget ?? ''}
                              onChange={(e) =>
                                onChange({
                                  ...spec,
                                  stress_certify_budget:
                                    e.target.value !== '' ? Number(e.target.value) : null,
                                })
                              }
                              className="input-instrument w-full px-2 py-1 rounded text-xs font-mono"
                            />
                          </div>
                        </div>
                      </div>
                    )}
                  </>
                )}

                {spec.mode === 'evals' && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --shard (I/N)
                        </label>
                        <FieldHelp
                          title="--shard"
                          text="Run round-robin shard I of N for each suite (e.g. 1/4). Partial shards are not leaderboard-comparable and cannot combine with --smoke or --parallel-suites > 1."
                        />
                      </div>
                      <input
                        type="text"
                        disabled={hasParallelOrSmoke}
                        value={spec.shard ?? ''}
                        onChange={(e) => {
                          const clean = e.target.value.trim() || null;
                          onChange({
                            ...spec,
                            shard: clean,
                            ...(clean
                              ? {
                                  smoke: false,
                                  parallel_suites:
                                    spec.parallel_suites && spec.parallel_suites > 1
                                      ? null
                                      : spec.parallel_suites,
                                }
                              : {}),
                          });
                        }}
                        placeholder={hasParallelOrSmoke ? 'blocked by smoke/pool' : '1/4'}
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono disabled:opacity-45"
                      />
                      {hasParallelOrSmoke && (
                        <div className="text-[10px] font-mono text-[var(--amber)] mt-1">
                          Cannot combine with --smoke or --parallel-suites &gt; 1.
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --suite-timeout (s)
                        </label>
                        <FieldHelp
                          title="--suite-timeout"
                          text="Per-suite wall-clock budget in seconds. Exceeding it marks the suite TIMEOUT (exit 2) without reaping partial containers; leave unset unless running unattended."
                        />
                      </div>
                      <input
                        type="number"
                        min={1}
                        placeholder="off"
                        value={spec.suite_timeout ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            suite_timeout: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                    {!isRemote && (
                      <div>
                        <div className="flex items-center gap-1 mb-1">
                          <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                            --eval-max-soft-tokens
                          </label>
                          <FieldHelp
                            title="--eval-max-soft-tokens"
                            text="Override the model processor's image soft-token budget for vision evals on a local gbench-launched server. Refused with --remote-endpoint."
                          />
                        </div>
                        <input
                          type="number"
                          min={1}
                          placeholder="processor default"
                          value={spec.eval_max_soft_tokens ?? ''}
                          onChange={(e) =>
                            onChange({
                              ...spec,
                              eval_max_soft_tokens: e.target.value
                                ? Number(e.target.value)
                                : null,
                            })
                          }
                          className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                        />
                      </div>
                    )}
                  </div>
                )}

                {!isRemote ? (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                    <div className="sm:col-span-2">
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --vllm-serve-args (owned flags &amp; --trust-remote-code rejected)
                        </label>
                        <FieldHelp
                          title="--vllm-serve-args"
                          text="Extra vllm serve arguments appended to the local server command (e.g. --kv-cache-dtype fp8). gbench-owned flags (--port, --model, --max-model-len, parsers, --api-key) and --trust-remote-code are refused."
                        />
                      </div>
                      <input
                        type="text"
                        value={spec.vllm_serve_args ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            vllm_serve_args: e.target.value.trim() || null,
                          })
                        }
                        placeholder="--kv-cache-dtype fp8"
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --min-free-gb
                        </label>
                        <FieldHelp
                          title="--min-free-gb"
                          text="Minimum free VRAM per GPU in GB; turns the model-aware weights-fit advisory into a hard pre-check."
                        />
                      </div>
                      <input
                        type="number"
                        min={0}
                        step={0.5}
                        placeholder="advisory"
                        value={spec.min_free_gb ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            min_free_gb:
                              e.target.value !== '' ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --timeout (s)
                        </label>
                        <FieldHelp
                          title="--timeout"
                          text="Per-request serving timeout in seconds on remote paths (per-read stall timeout for text; total cap for multimodal, default 600)."
                        />
                      </div>
                      <input
                        type="number"
                        min={1}
                        placeholder="600"
                        value={spec.timeout ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            timeout: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                    <div>
                      <div className="flex items-center gap-1 mb-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --mm-probe-timeout (s)
                        </label>
                        <FieldHelp
                          title="--mm-probe-timeout"
                          text="Seconds to wait for the remote multimodal capability probe (default 10s, or 120s with --personal)."
                        />
                      </div>
                      <input
                        type="number"
                        min={1}
                        placeholder="10"
                        value={spec.mm_probe_timeout ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...spec,
                            mm_probe_timeout: e.target.value ? Number(e.target.value) : null,
                          })
                        }
                        className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                      />
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
                  <div className="sm:col-span-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
                      <div className="flex items-center gap-1">
                        <label className="text-[11px] font-mono text-[var(--ink-secondary)]">
                          --tags (key:value)
                        </label>
                        <FieldHelp
                          title="--tags"
                          text="Metadata key:value tags stored with run outputs (alphanumeric, _, ., -). Auto-populated from local user, host, and GPU/remote target until edited."
                        />
                      </div>
                      <button
                        type="button"
                        onClick={resetAutoTags}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer shrink-0"
                      >
                        <RotateCcw className="w-2.5 h-2.5" />
                        <span>Reset auto-tags</span>
                      </button>
                    </div>
                    <input
                      type="text"
                      value={tagsText}
                      onChange={(e) => {
                        setUserEditedTags(true);
                        setTagsText(e.target.value);
                        onChange({ ...spec, tags: parseTokenList(e.target.value) });
                      }}
                      placeholder="user:alice, host:gpu-box, target:NVIDIA-H100"
                      className="input-instrument w-full px-2.5 py-1.5 rounded text-xs font-mono"
                    />
                  </div>
                  <div className="flex items-center gap-1.5 py-1.5 text-[11px] font-mono">
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={spec.skip_existing}
                        onChange={(e) =>
                          onChange({ ...spec, skip_existing: e.target.checked })
                        }
                        className="accent-[var(--accent)] shrink-0"
                      />
                      --skip-existing
                    </label>
                    <FieldHelp
                      title="--skip-existing"
                      text="Reuse a cached result under --results-dir when canonical_sync, run_shape, and scaffold_id match (cannot be combined with --smoke)."
                    />
                  </div>
                </div>

                <div className="panel-inset rounded p-3 grid grid-cols-1 sm:grid-cols-3 gap-3 items-center">
                  <div className="flex items-center gap-1.5">
                    <label className="flex items-center gap-2 text-xs font-mono cursor-pointer">
                      <input
                        type="checkbox"
                        checked={spec.gcs_sync}
                        onChange={(e) =>
                          onChange({ ...spec, gcs_sync: e.target.checked })
                        }
                        className="accent-[var(--accent)] shrink-0"
                      />
                      <span>Sync redacted run to GCS on completion</span>
                    </label>
                    <FieldHelp
                      title="Private GCS Sync"
                      text="Run fail-closed secret redaction (redact_tree) and upload results to the configured private GCS bucket once the job completes."
                    />
                  </div>
                  <input
                    type="text"
                    value={spec.gcs_bucket ?? ''}
                    onChange={(e) =>
                      onChange({ ...spec, gcs_bucket: e.target.value.trim() || null })
                    }
                    placeholder={
                      hardwareData?.gcs.bucket
                        ? `bucket: ${hardwareData.gcs.bucket}`
                        : 'gs://bucket override'
                    }
                    className="input-instrument w-full min-w-0 px-2.5 py-1.5 rounded text-xs font-mono"
                  />
                  <input
                    type="text"
                    value={spec.gcs_prefix ?? ''}
                    onChange={(e) =>
                      onChange({ ...spec, gcs_prefix: e.target.value.trim() || null })
                    }
                    placeholder={
                      hardwareData?.gcs.prefix
                        ? `prefix: ${hardwareData.gcs.prefix}`
                        : 'gbench-runs'
                    }
                    className="input-instrument w-full min-w-0 px-2.5 py-1.5 rounded text-xs font-mono"
                  />
                </div>
              </div>
            )}
          </section>
        </div>

        {/* Right 4 cols: Sticky CLI Preview + Dry-Run + Preflight + Enqueue */}
        <div className="lg:col-span-4 min-w-0">
          <CliPreviewRail
            spec={spec}
            catalog={catalog}
            capabilities={capabilities}
            onEnqueued={onEnqueued}
            onOpenRun={onOpenRun}
            onOpenQueue={onOpenQueue}
          />
        </div>
      </div>
    </div>
  );
}
