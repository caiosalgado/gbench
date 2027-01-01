import type { CatalogResponse, HardwareInfo, JobSpec } from '../types/gbench';

export const DEFAULT_NO_THINKING_MAX_TOKENS = 16384;
export const DEFAULT_THINKING_MAX_TOKENS = 32768;

export function defaultMaxOutputTokens(
  thinking: boolean,
  catalog?: CatalogResponse | null,
): number {
  if (thinking) {
    return catalog?.default_max_output_tokens?.thinking ?? DEFAULT_THINKING_MAX_TOKENS;
  }
  return catalog?.default_max_output_tokens?.no_thinking ?? DEFAULT_NO_THINKING_MAX_TOKENS;
}

export function createDefaultJobSpec(
  mode: JobSpec['mode'] = 'performance',
  recommendedGpus: number | null = 1,
): JobSpec {
  return {
    mode,
    models: ['google/gemma-4-E4B-it'],
    remote_endpoint: null,
    tokenizer: null,
    served_model_id: null,
    tokenizer_trust_remote_code: false,
    num_gpus: recommendedGpus ?? 1,
    num_servers: null,
    tensor_parallel: null,
    gpus: null,
    max_model_len: null,
    gpu_memory_utilization: null,
    tool_call_parser: null,
    reasoning_parser: null,
    vllm_serve_args: null,
    min_free_gb: null,
    mm_probe_timeout: null,
    timeout: null,

    preset: 'default',
    campaigns: [],
    text_only: false,
    multimodal_only: false,
    serving_only: false,
    throughput_only: false,
    personal: false,
    eval_thinking: false,
    batch_sizes: null,
    input_lengths: null,
    output_lengths: null,
    num_iterations: null,
    warmup_iterations: null,
    max_cv_percent: null,
    dataset: null,
    dataset_path: null,
    stress_test: false,
    no_stress_test: false,
    stress_threshold: null,
    itl_slo_ms: null,
    stress_reps: null,
    stress_client_procs: null,
    stress_max_qps: null,
    stress_max_prompts: null,
    stress_min_samples: null,
    stress_certify: null,
    stress_certify_budget: null,

    evals: [],
    evals_only: mode === 'evals',
    max_output_tokens: null,
    eval_limit: null,
    eval_concurrency: null,
    sandboxes: null,
    parallel_suites: null,
    temperature: null,
    eval_n_shot: null,
    eval_categories: null,
    attempt_count: null,
    suite_timeout: null,
    eval_max_soft_tokens: null,
    shard: null,
    preflight: false,
    smoke: false,
    exclude_nc: false,
    exclude_gated: false,
    exclude_undeclared: false,

    golden: false,
    golden_only: mode === 'golden',
    golden_track: 'all',
    golden_tasks: [],

    quality: false,
    quality_only: mode === 'quality',
    scenarios: [],
    gemmaclaw_commit: null,

    specdec_algorithm: null,
    draft_model: null,
    draft_length: 3,
    specdec_dataset: 'mtbench',
    specdec_dataset_path: null,
    specdec_speed_split: 'qualitative',
    specdec_random_isl: 1024,
    specdec_concurrency: 1,
    specdec_max_output_tokens: 1024,
    specdec_limit: null,
    specdec_warmup: 2,
    specdec_verify_golden: false,
    specdec_no_baseline: false,
    tp_size: null,
    ep_size: null,

    tags: [],
    skip_existing: false,
    gcs_sync: false,
    gcs_bucket: null,
    gcs_prefix: null,
    compute_profile: null,
  };
}

export function slugifyTagValue(raw: string): string {
  const cleaned = raw
    .trim()
    .replace(/[^A-Za-z0-9_.-]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned || 'unknown';
}

export function buildAutoTags(
  hw: HardwareInfo | undefined,
  isRemote: boolean,
  remoteEndpoint: string | null | undefined,
): string[] {
  const userSlug = slugifyTagValue(hw?.username ?? 'unknown');
  const hostSlug = slugifyTagValue(hw?.hostname ?? 'unknown');
  let targetTag: string;
  if (isRemote) {
    let remoteHost = '';
    if (remoteEndpoint) {
      try {
        const parsed = new URL(remoteEndpoint);
        remoteHost = parsed.hostname.replace(/^\[|\]$/g, '').replace(/:/g, '-');
      } catch {
        remoteHost = '';
      }
    }
    targetTag = remoteHost
      ? `target:remote-${slugifyTagValue(remoteHost)}`
      : 'target:remote';
  } else {
    targetTag = `target:${slugifyTagValue(hw?.gpu_model || 'local-gpu')}`;
  }
  return [`user:${userSlug}`, `host:${hostSlug}`, targetTag];
}

export function sanitizeSpecForMode(spec: JobSpec): JobSpec {
  const isRemote = spec.remote_endpoint !== null && spec.remote_endpoint !== undefined;

  const targetCleaned: JobSpec = isRemote
    ? {
        ...spec,
        num_gpus: null,
        num_servers: null,
        tensor_parallel: null,
        gpus: null,
        max_model_len: null,
        gpu_memory_utilization: null,
        tool_call_parser: null,
        reasoning_parser: null,
        vllm_serve_args: null,
        min_free_gb: null,
        eval_max_soft_tokens: null,
        throughput_only: false,
      }
    : {
        ...spec,
        remote_endpoint: null,
        tokenizer: null,
        served_model_id: null,
        tokenizer_trust_remote_code: false,
        smoke: false,
        parallel_suites: null,
      };

  const clearedPerf = {
    preset: 'default' as const,
    campaigns: [],
    text_only: false,
    multimodal_only: false,
    serving_only: false,
    throughput_only: false,
    personal: false,
    batch_sizes: null,
    input_lengths: null,
    output_lengths: null,
    num_iterations: null,
    warmup_iterations: null,
    max_cv_percent: null,
    dataset: null,
    dataset_path: null,
    stress_test: false,
    no_stress_test: false,
    stress_threshold: null,
    itl_slo_ms: null,
    stress_reps: null,
    stress_client_procs: null,
    stress_max_qps: null,
    stress_max_prompts: null,
    stress_min_samples: null,
    stress_certify: null,
    stress_certify_budget: null,
  };

  const clearedEvals = {
    num_servers: null,
    evals: [],
    evals_only: false,
    max_output_tokens: null,
    eval_limit: null,
    eval_concurrency: null,
    sandboxes: null,
    parallel_suites: null,
    temperature: null,
    eval_n_shot: null,
    eval_categories: null,
    attempt_count: null,
    suite_timeout: null,
    eval_max_soft_tokens: null,
    shard: null,
    preflight: false,
    smoke: false,
    exclude_nc: false,
    exclude_gated: false,
    exclude_undeclared: false,
  };

  const clearedGolden = {
    golden: false,
    golden_only: false,
    golden_track: 'all' as const,
    golden_tasks: [],
  };

  const clearedQuality = {
    quality: false,
    quality_only: false,
    scenarios: [],
    gemmaclaw_commit: null,
  };

  const clearedSpecdec = {
    specdec_algorithm: null,
    draft_model: null,
    draft_length: 3,
    specdec_dataset: 'mtbench' as const,
    specdec_dataset_path: null,
    specdec_speed_split: 'qualitative' as const,
    specdec_random_isl: 1024,
    specdec_concurrency: 1,
    specdec_max_output_tokens: 1024,
    specdec_limit: null,
    specdec_warmup: 2,
    specdec_verify_golden: false,
    specdec_no_baseline: false,
    tp_size: null,
    ep_size: null,
  };

  if (targetCleaned.mode === 'performance') {
    const campaigns = targetCleaned.personal ? [] : targetCleaned.campaigns;
    const stressTest = targetCleaned.personal ? false : targetCleaned.stress_test;
    const stressDisabled = targetCleaned.no_stress_test || targetCleaned.personal;
    return {
      ...targetCleaned,
      ...clearedEvals,
      ...clearedGolden,
      ...clearedQuality,
      ...clearedSpecdec,
      campaigns,
      throughput_only: targetCleaned.personal ? false : targetCleaned.throughput_only,
      input_lengths: campaigns.length > 0 ? null : targetCleaned.input_lengths,
      output_lengths: campaigns.length > 0 ? null : targetCleaned.output_lengths,
      stress_test: stressTest,
      stress_threshold: stressDisabled ? null : targetCleaned.stress_threshold,
      itl_slo_ms: stressDisabled ? null : targetCleaned.itl_slo_ms,
      stress_reps: stressDisabled ? null : targetCleaned.stress_reps,
      stress_certify: stressDisabled ? null : targetCleaned.stress_certify,
      stress_client_procs: stressTest ? targetCleaned.stress_client_procs : null,
      stress_max_qps: stressTest ? targetCleaned.stress_max_qps : null,
      stress_max_prompts: stressTest ? targetCleaned.stress_max_prompts : null,
      stress_min_samples: stressTest ? targetCleaned.stress_min_samples : null,
      stress_certify_budget: stressTest ? targetCleaned.stress_certify_budget : null,
    };
  }

  if (targetCleaned.mode === 'evals') {
    const hasShard = Boolean(targetCleaned.shard && targetCleaned.shard.trim());
    return {
      ...targetCleaned,
      ...clearedPerf,
      ...clearedGolden,
      ...clearedQuality,
      ...clearedSpecdec,
      evals_only: true,
      smoke: hasShard ? false : targetCleaned.smoke,
      parallel_suites:
        hasShard && (targetCleaned.parallel_suites ?? 1) > 1
          ? null
          : targetCleaned.parallel_suites,
    };
  }

  if (targetCleaned.mode === 'golden') {
    return {
      ...targetCleaned,
      ...clearedPerf,
      ...clearedEvals,
      ...clearedQuality,
      ...clearedSpecdec,
      eval_thinking: false,
      golden_only: true,
    };
  }

  if (targetCleaned.mode === 'specdec') {
    return {
      ...targetCleaned,
      ...clearedPerf,
      ...clearedEvals,
      ...clearedGolden,
      ...clearedQuality,
      temperature: targetCleaned.temperature,
    };
  }

  return {
    ...targetCleaned,
    ...clearedPerf,
    ...clearedEvals,
    ...clearedGolden,
    ...clearedSpecdec,
    quality_only: true,
  };
}

function formatPyFloat(val: number): string {
  return Number.isInteger(val) ? val.toFixed(1) : String(val);
}

export function buildCliTokenGroups(rawSpec: JobSpec): string[][] {
  const spec = sanitizeSpecForMode(rawSpec);
  const groups: string[][] = [];

  if (spec.models.length > 0) {
    groups.push(['--models', ...spec.models]);
  }

  const isRemoteMode =
    spec.remote_endpoint !== null && spec.remote_endpoint !== undefined;

  if (isRemoteMode) {
    const trimmedEndpoint = spec.remote_endpoint?.trim() ?? '';
    if (trimmedEndpoint) {
      groups.push([`--remote-endpoint=${trimmedEndpoint}`]);
    }
    if (spec.tokenizer) groups.push([`--tokenizer=${spec.tokenizer}`]);
    if (spec.served_model_id) groups.push([`--served-model-id=${spec.served_model_id}`]);
  } else {
    if (spec.num_gpus != null) groups.push([`--num-gpus=${spec.num_gpus}`]);
    if (spec.tensor_parallel != null) {
      groups.push([`--tensor-parallel=${spec.tensor_parallel}`]);
    }
    if (spec.gpus && spec.gpus.length > 0) {
      groups.push([`--gpus=${spec.gpus.join(',')}`]);
    }
    if (spec.max_model_len != null) groups.push([`--max-model-len=${spec.max_model_len}`]);
    if (spec.gpu_memory_utilization != null) {
      groups.push([`--gpu-memory-utilization=${formatPyFloat(spec.gpu_memory_utilization)}`]);
    }
    if (spec.tool_call_parser) {
      groups.push([`--tool-call-parser=${spec.tool_call_parser}`]);
    }
    if (spec.reasoning_parser) {
      groups.push([`--reasoning-parser=${spec.reasoning_parser}`]);
    }
    if (spec.vllm_serve_args) {
      groups.push([`--vllm-serve-args=${spec.vllm_serve_args}`]);
    }
    if (spec.min_free_gb != null) groups.push([`--min-free-gb=${formatPyFloat(spec.min_free_gb)}`]);
  }

  if (spec.mm_probe_timeout != null) {
    groups.push([`--mm-probe-timeout=${spec.mm_probe_timeout}`]);
  }
  if (spec.timeout != null) groups.push([`--timeout=${spec.timeout}`]);
  if (spec.tags.length > 0) groups.push(['--tags', ...spec.tags]);
  if (spec.skip_existing) groups.push(['--skip-existing']);

  if (spec.mode === 'performance') {
    groups.push([`--preset=${spec.preset}`]);
    if (spec.campaigns.length > 0) groups.push(['--campaign', ...spec.campaigns]);
    if (spec.personal) groups.push(['--personal']);
    if (spec.text_only) groups.push(['--text-only']);
    if (spec.multimodal_only) groups.push(['--multimodal-only']);
    if (spec.serving_only) groups.push(['--serving-only']);
    if (spec.throughput_only) groups.push(['--throughput-only']);
    if (spec.eval_thinking) groups.push(['--eval-thinking']);
    if (spec.batch_sizes && spec.batch_sizes.length > 0) {
      groups.push(['--batch-sizes', ...spec.batch_sizes.map(String)]);
    }
    if (spec.input_lengths && spec.input_lengths.length > 0) {
      groups.push(['--input-lengths', ...spec.input_lengths.map(String)]);
    }
    if (spec.output_lengths && spec.output_lengths.length > 0) {
      groups.push(['--output-lengths', ...spec.output_lengths.map(String)]);
    }
    if (spec.num_iterations != null) {
      groups.push([`--num-iterations=${spec.num_iterations}`]);
    }
    if (spec.warmup_iterations != null) {
      groups.push([`--warmup-iterations=${spec.warmup_iterations}`]);
    }
    if (spec.max_cv_percent != null) {
      groups.push([`--max-cv-percent=${formatPyFloat(spec.max_cv_percent)}`]);
    }
    if (spec.dataset) groups.push([`--dataset=${spec.dataset}`]);
    if (spec.dataset_path) groups.push([`--dataset-path=${spec.dataset_path}`]);
    if (spec.stress_test) groups.push(['--stress-test']);
    if (spec.no_stress_test) groups.push(['--no-stress-test']);
    if (spec.stress_threshold != null) {
      groups.push([`--stress-threshold=${spec.stress_threshold}`]);
    }
    if (spec.itl_slo_ms != null) groups.push([`--itl-slo-ms=${spec.itl_slo_ms}`]);
    if (spec.stress_reps != null) groups.push([`--stress-reps=${spec.stress_reps}`]);
    if (spec.stress_client_procs != null) {
      groups.push([`--stress-client-procs=${spec.stress_client_procs}`]);
    }
    if (spec.stress_max_qps != null) {
      groups.push([`--stress-max-qps=${formatPyFloat(spec.stress_max_qps)}`]);
    }
    if (spec.stress_max_prompts != null) {
      groups.push([`--stress-max-prompts=${spec.stress_max_prompts}`]);
    }
    if (spec.stress_min_samples != null) {
      groups.push([`--stress-min-samples=${spec.stress_min_samples}`]);
    }
    if (spec.stress_certify) groups.push([`--stress-certify=${spec.stress_certify}`]);
    if (spec.stress_certify_budget != null) {
      groups.push([`--stress-certify-budget=${formatPyFloat(spec.stress_certify_budget)}`]);
    }
  } else if (spec.mode === 'evals') {
    if (spec.evals.length > 0) groups.push(['--evals', ...spec.evals]);
    groups.push(['--evals-only']);
    if (spec.max_output_tokens != null) {
      groups.push([`--max-output-tokens=${spec.max_output_tokens}`]);
    }
    if (spec.eval_limit != null) groups.push([`--eval-limit=${spec.eval_limit}`]);
    if (spec.eval_concurrency != null) {
      groups.push([`--eval-concurrency=${spec.eval_concurrency}`]);
    }
    if (spec.sandboxes != null) groups.push([`--sandboxes=${spec.sandboxes}`]);
    if (spec.parallel_suites != null) {
      groups.push([`--parallel-suites=${spec.parallel_suites}`]);
    }
    if (spec.eval_thinking) groups.push(['--eval-thinking']);
    if (spec.temperature != null) groups.push([`--temperature=${formatPyFloat(spec.temperature)}`]);
    if (spec.eval_n_shot != null) groups.push([`--eval-n-shot=${spec.eval_n_shot}`]);
    if (spec.eval_categories) {
      groups.push([`--eval-categories=${spec.eval_categories}`]);
    }
    if (spec.attempt_count != null) {
      groups.push([`--attempt-count=${spec.attempt_count}`]);
    }
    if (spec.suite_timeout != null) {
      groups.push([`--suite-timeout=${spec.suite_timeout}`]);
    }
    if (spec.eval_max_soft_tokens != null) {
      groups.push([`--eval-max-soft-tokens=${spec.eval_max_soft_tokens}`]);
    }
    if (spec.shard) groups.push([`--shard=${spec.shard}`]);
    if (spec.preflight) groups.push(['--preflight']);
    if (spec.smoke) groups.push(['--smoke']);
    if (spec.exclude_nc) groups.push(['--exclude-nc']);
    if (spec.exclude_gated) groups.push(['--exclude-gated']);
    if (spec.exclude_undeclared) groups.push(['--exclude-undeclared']);
  } else if (spec.mode === 'golden') {
    groups.push(['--golden-only']);
    if (spec.golden_track && spec.golden_track !== 'all') {
      groups.push([`--golden-track=${spec.golden_track}`]);
    }
    if (spec.golden_tasks.length > 0) {
      groups.push(['--golden-tasks', ...spec.golden_tasks]);
    }
  } else if (spec.mode === 'quality') {
    groups.push(['--quality-only']);
    if (spec.eval_thinking) groups.push(['--eval-thinking']);
    if (spec.scenarios.length > 0) groups.push(['--scenarios', ...spec.scenarios]);
    if (spec.gemmaclaw_commit) {
      groups.push([`--gemmaclaw-commit=${spec.gemmaclaw_commit}`]);
    }
  } else if (spec.mode === 'specdec') {
    groups.push(['--specdec-only']);
    if (spec.specdec_algorithm) {
      groups.push([`--specdec-algorithm=${spec.specdec_algorithm}`]);
    }
    if (spec.draft_model) groups.push([`--draft-model=${spec.draft_model}`]);
    const isSpec = Boolean(spec.specdec_algorithm || spec.draft_model);
    if (isSpec && spec.draft_length != null) {
      const dls = Array.isArray(spec.draft_length) ? spec.draft_length : [spec.draft_length];
      if (dls.length > 0) {
        groups.push(['--draft-length', ...dls.map(String)]);
      }
    }
    if (spec.specdec_dataset) {
      groups.push([`--specdec-dataset=${spec.specdec_dataset}`]);
    }
    if (spec.specdec_dataset_path) {
      groups.push([`--specdec-dataset-path=${spec.specdec_dataset_path}`]);
    }
    if (spec.specdec_dataset === 'speed' && spec.specdec_speed_split) {
      groups.push([`--specdec-speed-split=${spec.specdec_speed_split}`]);
    }
    if (spec.specdec_dataset === 'random' && spec.specdec_random_isl != null) {
      groups.push([`--specdec-random-isl=${spec.specdec_random_isl}`]);
    }
    if (spec.specdec_concurrency != null) {
      const cs = Array.isArray(spec.specdec_concurrency)
        ? spec.specdec_concurrency
        : [spec.specdec_concurrency];
      if (cs.length > 0) {
        groups.push(['--specdec-concurrency', ...cs.map(String)]);
      }
    }
    if (spec.specdec_max_output_tokens != null) {
      groups.push([`--specdec-max-output-tokens=${spec.specdec_max_output_tokens}`]);
    }
    if (spec.specdec_limit != null) {
      groups.push([`--specdec-limit=${spec.specdec_limit}`]);
    }
    if (spec.specdec_warmup != null) {
      groups.push([`--specdec-warmup=${spec.specdec_warmup}`]);
    }
    if (spec.specdec_verify_golden) {
      groups.push(['--specdec-verify-golden']);
    }
    if (spec.specdec_no_baseline) {
      groups.push(['--specdec-no-baseline']);
    }
    if (spec.tp_size != null) groups.push([`--tp-size=${spec.tp_size}`]);
    if (spec.ep_size != null) groups.push([`--ep-size=${spec.ep_size}`]);
    if (spec.eval_thinking) groups.push(['--eval-thinking']);
    if (spec.temperature != null) groups.push([`--temperature=${formatPyFloat(spec.temperature)}`]);
  }

  return groups;
}

export function buildCliTokens(spec: JobSpec): string[] {
  return buildCliTokenGroups(spec).flat();
}

export function shellQuoteToken(tok: string): string {
  if (/^[A-Za-z0-9_./:=,@+-]+$/.test(tok)) return tok;
  return `'${tok.replace(/'/g, "'\\''")}'`;
}

export function formatCliTokenForShell(tok: string): string {
  if (tok.startsWith('--')) {
    const eqIdx = tok.indexOf('=');
    if (eqIdx > 2) {
      const flag = tok.slice(0, eqIdx);
      const val = tok.slice(eqIdx + 1);
      return `${flag}=${shellQuoteToken(val)}`;
    }
    return tok;
  }
  return shellQuoteToken(tok);
}

export function formatCliCommand(tokensOrGroups: string[] | string[][]): string {
  if (tokensOrGroups.length === 0) return 'gbench';
  let groups: string[][];
  if (Array.isArray(tokensOrGroups[0])) {
    groups = tokensOrGroups as string[][];
  } else {
    groups = [];
    for (const tok of tokensOrGroups as string[]) {
      if (tok.startsWith('--') || groups.length === 0) {
        groups.push([tok]);
      } else {
        groups[groups.length - 1].push(tok);
      }
    }
  }
  if (groups.length === 0) return 'gbench';
  const lines = [
    'gbench',
    ...groups.map((grp) => grp.map(formatCliTokenForShell).join(' ')),
  ];
  return lines
    .map((line, idx) => {
      const prefix = idx === 0 ? '' : '  ';
      const suffix = idx < lines.length - 1 ? ' \\' : '';
      return `${prefix}${line}${suffix}`;
    })
    .join('\n');
}

export function clientSideSpecWarnings(
  rawSpec: JobSpec,
  catalog: CatalogResponse | null,
): string[] {
  const spec = sanitizeSpecForMode(rawSpec);
  const issues: string[] = [];
  const isRemote =
    spec.remote_endpoint !== null && spec.remote_endpoint !== undefined;

  if (isRemote) {
    if (!spec.remote_endpoint?.trim()) {
      issues.push('--remote-endpoint is required in Remote Endpoint mode.');
    }
    if (!spec.tokenizer) {
      issues.push('--tokenizer is required when --remote-endpoint is set.');
    }
    if (spec.throughput_only) {
      issues.push('--throughput-only cannot be used with --remote-endpoint.');
    }
    if (spec.eval_max_soft_tokens != null) {
      issues.push('--eval-max-soft-tokens cannot be used with --remote-endpoint.');
    }
  } else {
    if (spec.models.length === 0) {
      issues.push('At least one model (--models) is required for local runs.');
    }
    if (!spec.preflight && (!spec.num_gpus || spec.num_gpus < 1)) {
      issues.push('--num-gpus is required for local runs.');
    } else if (
      spec.num_gpus &&
      spec.num_gpus >= 1 &&
      spec.tensor_parallel != null &&
      (spec.num_gpus % spec.tensor_parallel !== 0 ||
        (spec.tensor_parallel & (spec.tensor_parallel - 1)) !== 0)
    ) {
      issues.push('--tensor-parallel must be a power of 2 dividing --num-gpus.');
    }
    if (spec.gpus && spec.gpus.length > 0 && spec.num_gpus && spec.gpus.length !== spec.num_gpus) {
      issues.push(`Selected GPUs (${spec.gpus.length}) must equal --num-gpus (${spec.num_gpus}).`);
    }
  }

  if (spec.mode === 'evals') {
    const motExplicit = spec.max_output_tokens != null;
    const effectiveMaxTokens = motExplicit
      ? spec.max_output_tokens!
      : defaultMaxOutputTokens(spec.eval_thinking, catalog);
    const logprobAll = new Set([
      'arc_challenge',
      'arc_easy',
      'boolq',
      'hellaswag',
      'lambada_openai',
      'long_context_ppl',
      'mmlu',
      'paloma',
      'piqa',
      'truthfulqa_mc',
      'wikitext',
      'winogrande',
      'wmdp',
    ]);
    const evalTokens = spec.evals
      .flatMap((item) => String(item).split(','))
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);
    const logprobOnlyDefault =
      !motExplicit &&
      !isRemote &&
      spec.max_model_len != null &&
      spec.max_model_len > 0 &&
      evalTokens.length > 0 &&
      evalTokens.every((t) => logprobAll.has(t));
    if (effectiveMaxTokens < 1) {
      issues.push('--max-output-tokens must be a positive integer.');
    } else if (
      !isRemote &&
      !logprobOnlyDefault &&
      spec.max_model_len != null &&
      spec.max_model_len > 0 &&
      effectiveMaxTokens > spec.max_model_len - 256
    ) {
      issues.push('--max-output-tokens must leave at least 256 tokens within --max-model-len.');
    }

    if (catalog) {
      const selected = new Set(spec.evals);
      const selectedAll = selected.has('all') || selected.size === 0;
      const selectedSafety = selected.has('safety');
      const selectedPt = selected.has('pt');
      const selectedAudio = selected.has('audio');
      const safetySet = new Set(catalog.safety_suites ?? []);
      const ptSet = new Set(catalog.pt_suites ?? []);
      const audioSet = new Set(catalog.audio_suites ?? []);

      const matchedSuites = catalog.suites.filter((s) => {
        if (selectedAll && !s.named_only) return true;
        if (selected.has(s.name)) return true;
        if (selectedSafety && safetySet.has(s.name)) return true;
        if (selectedPt && ptSet.has(s.name)) return true;
        if (selectedAudio && audioSet.has(s.name)) return true;
        return false;
      });
      const survivingSuites = matchedSuites.filter((s) => {
        if (spec.exclude_nc && s.license_tier === 'non-commercial') return false;
        if (spec.exclude_gated && s.gated) return false;
        if (spec.exclude_undeclared && s.license_tier === 'undeclared') return false;
        return true;
      });
      if (matchedSuites.length > 0 && survivingSuites.length === 0) {
        issues.push(
          'All selected suites are excluded by the active license/gating guards (--exclude-nc / --exclude-gated / --exclude-undeclared).',
        );
      }

      if (!isRemote && !spec.preflight && !spec.tool_call_parser) {
        const needsTools = survivingSuites.some((s) => s.tool_calling);
        if (needsTools) {
          issues.push(
            '--tool-call-parser is required locally for tool-calling suites (e.g. gemma4, hermes).',
          );
        }
      }
    }

    if (!isRemote && !spec.preflight && spec.eval_thinking && !spec.reasoning_parser) {
      issues.push(
        "--reasoning-parser is required on local --eval-thinking evals (pass 'none' if unsupported).",
      );
    }
    if ((spec.smoke || (spec.parallel_suites ?? 1) > 1) && !isRemote) {
      issues.push('--smoke and --parallel-suites require --remote-endpoint.');
    }
    if (spec.smoke && spec.skip_existing) {
      issues.push('--skip-existing cannot be combined with --smoke.');
    }
  }

  if (
    spec.personal &&
    (spec.campaigns.length > 0 || spec.stress_test || spec.throughput_only)
  ) {
    issues.push(
      '--personal cannot be combined with --campaign, --stress-test, or --throughput-only.',
    );
  }

  if (spec.shard && (spec.smoke || (spec.parallel_suites ?? 1) > 1)) {
    issues.push('--shard cannot be combined with --smoke or --parallel-suites > 1.');
  }

  if (!isRemote && spec.mode === 'golden' && !spec.tool_call_parser && catalog) {
    const selectedTaskIds = new Set(spec.golden_tasks);
    const track = (spec.golden_track || 'all').toLowerCase();
    const needsTools = catalog.golden_tasks.some((t) => {
      if (selectedTaskIds.size > 0 && !selectedTaskIds.has(t.id)) return false;
      const taskTrack = (t.track || 'capability').toLowerCase();
      if (track !== 'all' && taskTrack !== track) return false;
      return Boolean(t.sends_tools ?? (t.tools && t.tools.length > 0));
    });
    if (needsTools) {
      issues.push(
        '--tool-call-parser is required locally for Golden Set tool-calling tasks (e.g. gemma4, hermes).',
      );
    }
  }

  if (!isRemote && spec.mode === 'quality') {
    if (!spec.tool_call_parser) {
      issues.push('--tool-call-parser is required for local GemmaClaw quality runs.');
    }
    if (spec.eval_thinking && !spec.reasoning_parser) {
      issues.push(
        "--reasoning-parser is required on local --eval-thinking quality runs (pass 'none' if unsupported).",
      );
    }
  }

  if (spec.mode === 'specdec') {
    const algosNeedingDraft = new Set(['eagle', 'eagle3', 'dflash', 'dspark', 'draft_model']);
    if (spec.specdec_algorithm && algosNeedingDraft.has(spec.specdec_algorithm) && !spec.draft_model) {
      issues.push(
        `--draft-model is required for --specdec-algorithm=${spec.specdec_algorithm}.`,
      );
    }
    if (!isRemote && spec.specdec_verify_golden && !spec.tool_call_parser) {
      issues.push(
        '--tool-call-parser is required locally when --specdec-verify-golden is enabled.',
      );
    }
  }

  return issues;
}
