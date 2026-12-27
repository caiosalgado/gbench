export type BenchmarkMode =
  | 'performance'
  | 'evals'
  | 'golden'
  | 'quality'
  | 'specdec';
export type GoldenTrack = 'all' | 'capability' | 'api_contract';
export type LicenseTier =
  | 'permissive'
  | 'share-alike'
  | 'non-commercial'
  | 'copyleft'
  | 'undeclared';
export type SpecDecAlgorithm = 'mtp' | 'eagle' | 'eagle3' | 'dflash' | 'dspark' | 'ngram' | 'draft_model';
export type SpecDecDataset = 'mtbench' | 'speed' | 'random';
export type SpecDecSpeedSplit =
  | 'qualitative'
  | 'throughput_1k'
  | 'throughput_2k'
  | 'throughput_8k'
  | 'throughput_16k'
  | 'throughput_32k';

export type CampaignName =
  | 'chat-like'
  | 'agentic'
  | 'prefill-heavy'
  | 'decode-heavy'
  | 'mixed'
  | 'long-decode';

export type PresetName = 'quick' | 'default';
export type DatasetName = 'random' | 'custom' | 'hf';
export type StressCertifyMode = 'auto' | 'always' | 'off';

export interface JobSpec {
  mode: BenchmarkMode;

  // Target & model selection
  models: string[];
  remote_endpoint?: string | null;
  tokenizer?: string | null;
  served_model_id?: string | null;
  tokenizer_trust_remote_code: boolean;

  // Local vLLM server / GPU controls
  num_gpus?: number | null;
  num_servers?: number | null;
  tensor_parallel?: number | null;
  gpus?: string[] | null;
  max_model_len?: number | null;
  gpu_memory_utilization?: number | null;
  tool_call_parser?: string | null;
  reasoning_parser?: string | null;
  vllm_serve_args?: string | null;
  min_free_gb?: number | null;
  mm_probe_timeout?: number | null;
  timeout?: number | null;

  // Performance & Stress options
  preset: PresetName;
  campaigns: CampaignName[];
  text_only: boolean;
  multimodal_only: boolean;
  serving_only: boolean;
  throughput_only: boolean;
  personal: boolean;
  eval_thinking: boolean;
  batch_sizes?: number[] | null;
  input_lengths?: number[] | null;
  output_lengths?: number[] | null;
  num_iterations?: number | null;
  warmup_iterations?: number | null;
  max_cv_percent?: number | null;
  dataset?: DatasetName | null;
  dataset_path?: string | null;
  stress_test: boolean;
  no_stress_test: boolean;
  stress_threshold?: number | null;
  itl_slo_ms?: number | null;
  stress_reps?: number | null;
  stress_client_procs?: number | null;
  stress_max_qps?: number | null;
  stress_max_prompts?: number | null;
  stress_min_samples?: number | null;
  stress_certify?: StressCertifyMode | null;
  stress_certify_budget?: number | null;

  // Public Evals options
  evals: string[];
  evals_only: boolean;
  max_output_tokens?: number | null;
  eval_limit?: number | null;
  eval_concurrency?: number | null;
  sandboxes?: number | null;
  parallel_suites?: number | null;
  temperature?: number | null;
  eval_n_shot?: number | null;
  eval_categories?: string | null;
  attempt_count?: number | null;
  suite_timeout?: number | null;
  eval_max_soft_tokens?: number | null;
  shard?: string | null;
  preflight: boolean;
  smoke: boolean;
  exclude_nc: boolean;
  exclude_gated: boolean;
  exclude_undeclared: boolean;

  // Golden Set options
  golden: boolean;
  golden_only: boolean;
  golden_track?: GoldenTrack;
  golden_tasks: string[];

  // Quality (GemmaClaw) options
  quality: boolean;
  quality_only: boolean;
  scenarios: string[];
  gemmaclaw_commit?: string | null;

  // Speculative Decoding / MTP options
  specdec_algorithm?: SpecDecAlgorithm | null;
  draft_model?: string | null;
  draft_length?: number | number[] | null;
  specdec_dataset?: SpecDecDataset | null;
  specdec_dataset_path?: string | null;
  specdec_speed_split?: SpecDecSpeedSplit | null;
  specdec_random_isl?: number | null;
  specdec_concurrency?: number | number[] | null;
  specdec_max_output_tokens?: number | null;
  specdec_limit?: number | null;
  specdec_warmup?: number | null;
  specdec_verify_golden?: boolean;
  specdec_no_baseline?: boolean;
  tp_size?: number | null;
  ep_size?: number | null;

  // Output & GCS options
  tags: string[];
  skip_existing: boolean;
  gcs_sync: boolean;
  gcs_bucket?: string | null;
  gcs_prefix?: string | null;
  compute_profile?: string | null;
}

export interface PillarCatalog {
  id: string;
  title: string;
  label: string;
  suites: string[];
}

export interface SuiteCatalogItem {
  name: string;
  pillar: string;
  pillar_title: string;
  named_only: boolean;
  tool_calling: boolean;
  requires_image: boolean;
  sandboxed: boolean;
  per_task_network: boolean;
  categories: string[];
  canonical_sync: Record<string, unknown>;
  license_id?: string;
  license_tier?: LicenseTier;
  gated?: boolean;
}

export interface GoldenTaskMessage {
  role: string;
  content: unknown;
  name?: string;
  tool_calls?: unknown[];
  tool_call_id?: string;
}

export interface GoldenTaskItem {
  id: string;
  title?: string;
  track?: string;
  category: string;
  description: string;
  version?: string | null;
  messages?: GoldenTaskMessage[];
  tools?: unknown[];
  sends_tools?: boolean;
}

export interface GoldenGroupBreakdown {
  total?: number;
  total_tasks?: number;
  applicable?: number;
  applicable_tasks?: number;
  passed?: number;
  passed_cases?: number;
  failed?: number;
  failed_cases?: number;
  error?: number;
  error_cases?: number;
  not_applicable?: number;
  not_applicable_cases?: number;
  accuracy_percent?: number | null;
  status?: string;
}

export interface GoldenTwinDiagnostic {
  base_task_id?: string;
  twin_task_id?: string;
  base_status?: string;
  twin_status?: string;
  attribution?: string;
}

export interface CatalogResponse {
  pillars: PillarCatalog[];
  suites: SuiteCatalogItem[];
  builtin_all_count: number;
  audio_suites?: string[];
  pt_suites?: string[];
  safety_suites?: string[];
  total_suites_count: number;
  named_only_suites: string[];
  campaigns: Record<string, { ttft_ms: number; itl_ms: number }>;
  eval_categories: Record<string, string[]>;
  golden_tasks: GoldenTaskItem[];
  default_gemmaclaw_commit: string;
  default_max_output_tokens?: {
    no_thinking: number;
    thinking: number;
  };
  judge_cascade?: string[];
  presets: PresetName[];
  datasets: DatasetName[];
  stress_certify_modes: StressCertifyMode[];
}

export interface GpuInventoryItem {
  index: number;
  uuid: string;
  gpu_name?: string | null;
  total_gb: number;
  free_gb: number;
  pids: number[];
  idle: boolean;
}

export interface DockerNetworksInfo {
  capacity: number;
  in_use: number;
  free: number;
  pools_source?: string;
}

export interface HardwareInfo {
  username?: string;
  hostname?: string;
  gpu_model?: string | null;
  gpus: number;
  gpus_idle: number;
  gpu_total_vram_gb: number;
  gpu_free_vram_gb: number;
  gpu_idle_free_vram_gb: number | null;
  gpu_idle_total_vram_gb: number | null;
  cpu_cores: number;
  ram_total_gb: number;
  ram_available_gb: number;
  docker: boolean;
  docker_networks: DockerNetworksInfo | null;
  gpu_inventory: GpuInventoryItem[];
  nvidia_smi_available: boolean;
  recommended: {
    num_gpus: number | null;
    sandboxes: number | null;
    reasons: Record<string, string>;
  };
}

export interface LeaseRecord {
  job_id: string;
  gpu_uuids: string[];
  server_port: number | null;
  docker_subnets: number;
  acquired_at: string;
}

export interface GcsStatus {
  configured: boolean;
  available: boolean;
  bucket: string | null;
  prefix: string;
}

export interface HardwareResponse {
  hardware: HardwareInfo;
  leases: LeaseRecord[];
  paused: boolean;
  gcs: GcsStatus;
}

export type JobStatus =
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'failed'
  | 'harness_error'
  | 'cancelled'
  | 'interrupted';

export interface JobProgress {
  completed: number;
  total: number | null;
  phase: string | null;
  unit: string;
}

export interface JobSummary {
  id: string;
  status: JobStatus;
  priority: number;
  position: number;
  mode: BenchmarkMode;
  spec: JobSpec;
  argv: string[];
  results_dir: string;
  run_id: string | null;
  pid: number | null;
  pgid: number | null;
  exit_code: number | null;
  error: string | null;
  gcs_status: string | null;
  gcs_uri: string | null;
  gcs_error?: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  lease: LeaseRecord | null;
  progress?: JobProgress | null;
  owner?: string | null;
}

export interface ProbeResult {
  ok: boolean;
  exit_code: number;
  timed_out?: boolean;
  errors?: string[];
  argv: string[];
  output: string;
}

export interface RunIndexEntry {
  run_id: string;
  dedup_key?: string;
  source: 'local' | 'gcs' | 'synced';
  local_path: string | null;
  gcs_prefix: string | null;
  gcs_uri?: string | null;
  host: string | null;
  started_at: string;
  gbench_commit: string | null;
  models: string[];
  tags: string[];
  benchmark_mode: string | null;
  summary: RunSummary | null;
  metadata: Record<string, unknown> | null;
}

export interface RunSummary {
  timestamp?: string;
  total_configurations?: number;
  successful_configurations?: number;
  failed_configurations?: number;
  completed_with_errors_configurations?: number;
  models?: SummaryRecord[];
  failures?: SummaryRecord[];
  [key: string]: unknown;
}

export type SpecDecOverall = {
  output_tok_s?: number | null;
  mean_acceptance_length?: number | null;
  [key: string]: unknown;
};

export type SpecDecSpeedup = {
  output_tok_s_speedup?: number | null;
  [key: string]: unknown;
};

export type SpecDecSweepPoint = {
  draft_length?: number | null;
  concurrency?: number | null;
  overall?: SpecDecOverall | null;
  speedup?: SpecDecSpeedup | null;
  [key: string]: unknown;
};

export interface SummaryRecord {
  // Speculative Decoding / MTP (benchmark_type "specdec")
  specdec_config?: {
    algorithm?: string | null;
    draft_model?: string | null;
    draft_length?: number | null;
    draft_lengths?: number[] | null;
    concurrency?: number | null;
    concurrencies?: number[] | null;
    dataset?: string | null;
    speed_split?: string | null;
    [key: string]: unknown;
  } | null;
  overall?: SpecDecOverall | null;
  speedup?: SpecDecSpeedup | null;
  runs?: SpecDecSweepPoint[] | null;
  benchmark_type?: string;
  eval_name?: string;
  model?: string;
  model_name?: string;
  model_short?: string;
  format?: string;
  thinking?: boolean;
  status?: string;
  status_reason?: string | null;
  judge_failures?: number | null;
  failed?: boolean;
  failure_kind?: string;
  error?: string;
  skip_reason?: string | null;
  duration_s?: number;

  // Eval metrics
  accuracy?: number | null;
  higher_is_better?: boolean;
  metric?: string | null;
  accuracy_withheld_reason?: string | null;
  total_questions?: number;
  correct_answers?: number | null;
  effective_n?: number | null;
  low_diversity?: boolean;
  attempts?:
    | number
    | {
        attempts_per_sample?: number;
        [key: string]: unknown;
      };
  attempt_count?: number;
  eval_limit_plan?: {
    limit?: number;
    samples?: number;
    per_setting?: number;
    attempts_per_sample?: number;
    [key: string]: unknown;
  } | null;
  headline_metrics?: Record<string, number | string> | null;
  category_accuracy?: Record<
    string,
    { total?: number; correct?: number | null; accuracy?: number | null }
  >;

  // Provenance & Comparability
  subject_id?: string | null;
  scaffold_id?: string | null;
  served_model_id?: string | null;
  leaderboard_comparable?: boolean | null;
  leaderboard_comparable_reason?: string | null;
  comparability_reasons?: string[] | null;
  run_shape?: Record<string, unknown> | null;
  gbench?: { commit?: string; [key: string]: unknown } | null;

  // Serving & Throughput metrics
  campaign?: string | null;
  multimodal?: boolean;
  batch_size?: number | string;
  input_length?: number | string;
  input_len?: number | string;
  input_length_nominal?: number | string;
  output_length?: number | string;
  output_len?: number | string;
  dataset?: string | null;
  workload_dataset?: string | null;
  ttft_p50_ms?: number;
  median_ttft_ms?: number;
  mean_ttft_ms?: number;
  ttft_p99_ms?: number;
  p99_ttft_ms?: number;
  tpot_p50_ms?: number;
  median_tpot_ms?: number;
  mean_tpot_ms?: number;
  itl_p50_ms?: number;
  median_itl_ms?: number;
  output_tokens_per_second?: number;
  output_tokens_per_second_mean?: number;
  output_throughput?: number;
  output_throughput_mean?: number;
  output_token_throughput?: number;
  total_tokens_per_second?: number;
  total_tokens_per_second_mean?: number;
  total_throughput?: number;
  total_throughput_mean?: number;
  total_token_throughput?: number;
  request_throughput?: number;
  request_throughput_mean?: number;
  requests_per_second?: number;
  requests_per_second_mean?: number;
  repeatability_metric?: string | null;
  output_tokens_per_second_cv_percent?: number | null;
  output_throughput_cv_percent?: number | null;
  total_tokens_per_second_cv_percent?: number | null;
  request_throughput_cv_percent?: number | null;
  p99_ttft_run_to_run_cv_percent?: number | null;
  tpot_cv_percent?: number | null;
  ttft_cv_percent?: number | null;
  mean_tpot_ms_cv_percent?: number | null;
  repeatability_valid?: boolean | null;
  max_cv_percent?: number | null;
  min_acceptable_cv_percent?: number | null;
  run_fingerprint?: {
    multimodal?: boolean;
    [key: string]: unknown;
  } | null;

  // Stress test metrics
  stress_test?: boolean;
  ttft_threshold_ms?: number;
  itl_threshold_ms?: number;
  max_sustainable_qps?: number | null;
  max_sustainable_qps_certified?: boolean;
  max_sustainable_throughput?: number | null;
  little_law_n_users?: number | null;
  mean_e2e_ms?: number | null;
  p99_tpot_ms?: number | null;
  p99_itl_ms?: number | null;
  p99_itl_per_token_ms?: number | null;
  p99_itl_server_ms?: number | null;
  itl_gated_ms?: number | null;
  itl_slo_source?: string | null;
  brackets?: {
    brackets?: Array<{ pass: number; fail: number }>;
    consistent?: boolean;
    headline?: number;
  } | null;
  certification?: {
    certified?: boolean;
    outcome?: string;
    reason?: string;
    note?: string;
    needed_min?: number;
    n_per_probe?: number;
    resolution_pct?: number | null;
    censored_at_cap?: boolean;
    interval?: [number, number | null];
  } | null;
  sweep_points?: StressSweepPoint[];
  certification_points?: StressSweepPoint[];

  // Quality (GemmaClaw) metrics
  gemmaclaw_commit?: string;
  total_scenarios?: number;
  passed_scenarios?: number;
  failed_scenarios?: number;
  blocked_scenarios?: number;
  pass_rate?: number | null;
  pass_rate_withheld_reason?: string | null;
  infra_required_scenarios?: Array<{
    id?: string;
    title?: string;
    providers?: string[];
    suite_status?: string;
  }>;
  harness_error_scenarios?: Array<{
    id?: string;
    title?: string;
    suite_status?: string;
    harness_errors?: Record<string, number>;
  }>;
  unattributed_harness_errors?: Record<string, number>;
  harness_errors?: Record<string, number> | string[];
  raw_results?: {
    scenarios?: Array<{
      name?: string;
      status?: string;
      steps?: Array<{ name?: string; status?: string; details?: string }>;
      details?: string;
      error?: string;
      [key: string]: unknown;
    }>;
    [key: string]: unknown;
  };

  // Golden Set metrics
  requested_model?: string | null;
  golden_track?: string | null;
  total_tasks?: number;
  applicable_tasks?: number;
  passed_cases?: number;
  failed_cases?: number;
  error_cases?: number;
  not_applicable_cases?: number;
  accuracy_percent?: number | null;
  by_track?: Record<string, GoldenGroupBreakdown> | null;
  by_category?: Record<string, GoldenGroupBreakdown> | null;
  twin_diagnostics?: Record<string, GoldenTwinDiagnostic> | null;
  chat_template_leak_check?: {
    tokenizer?: string;
    tokenizer_source?: string;
    trust_remote_code?: boolean;
    chat_template_source?: string;
    tokenizer_class?: string;
    tokens?: string[];
    excluded?: string[];
    chat_template_found?: boolean;
    [key: string]: unknown;
  } | null;
  task_results?: Array<{
    task_id?: string;
    title?: string;
    track?: string;
    category?: string;
    status?: string;
    passed?: boolean;
    details?: string;
    match_type?: string;
    response_text?: string;
    tool_calls?: Array<Record<string, unknown>>;
    chat_template_tokens_checked?: number;
    sampling?: {
      temperature?: number;
      max_tokens?: number;
      [key: string]: unknown;
    } | null;
  }>;

  [key: string]: unknown;
}

export interface StressSweepPoint {
  arrival_qps?: number;
  request_rate_qps?: number;
  achieved_qps?: number;
  p99_ttft_ms?: number;
  p99_itl_ms?: number;
  p99_itl_per_token_ms?: number;
  p99_itl_server_ms?: number;
  p99_itl_server_bucket?: string;
  p99_tpot_ms?: number;
  itl_gated_ms?: number;
  itl_slo_source?: string;
  slo_attainment?: number;
  verdict?: string;
  passed?: boolean;
  client_bound?: boolean;
  [key: string]: unknown;
}

export interface RunDetail extends RunIndexEntry {
  files: string[];
  results: SummaryRecord[];
}

export interface TracesResponse {
  run_id: string;
  suite: string;
  total: number;
  offset: number;
  limit: number;
  traces: Array<Record<string, unknown>>;
}

export interface ScaffoldFieldDiff {
  baseline?: unknown;
  candidate?: unknown;
}

export interface ScaffoldDiffEntry {
  pillar: string;
  scaffold_ids: Record<string, string | null>;
  fields: Record<string, ScaffoldFieldDiff>;
  values_by_run?: Record<string, Record<string, unknown>>;
}

export interface FailureDetail {
  model?: string | null;
  format?: string | null;
  status?: string | null;
  failure_kind?: string | null;
  error?: string | null;
  skip_reason?: string | null;
  accuracy_withheld_reason?: string | null;
}

export interface FailureDiffEntry {
  benchmark_type: string;
  eval_name?: string | null;
  model?: string | null;
  format?: string | null;
  statuses: Record<string, 'completed' | 'failed' | 'missing'>;
  failures: Record<string, FailureDetail>;
}

export interface CompareResponse {
  runs: RunDetail[];
  comparable: boolean;
  scaffold_ids: string[];
  divergences: string[];
  scaffold_diffs?: ScaffoldDiffEntry[];
  failure_diffs?: FailureDiffEntry[];
}

export interface SyncResponse {
  status: string;
  run_id?: string;
  gcs_uri?: string;
  uploaded_files?: number;
  redacted_files?: number;
  error?: string;
  unwritable?: string[];
  reason?: string;
}

export interface PrincipalInfo {
  id: string;
  email?: string | null;
  display_name?: string | null;
  roles: string[];
  badges: string[];
}

export interface QuotaSnapshot {
  remaining: number | null;
  limit: number | null;
  unit: string;
  label: string;
  unlimited: boolean;
}

export interface ComputeProfile {
  id: string;
  label: string;
  description: string;
  gpu_type?: string | null;
  gpus_per_node?: number | null;
  region?: string | null;
  available: boolean;
  reason?: string | null;
  metadata?: Record<string, unknown>;
}

export interface CapabilitiesFeatures {
  remote_only?: boolean;
  local_serving?: boolean;
  local_serving_reason?: string | null;
  managed_compute?: boolean;
  [key: string]: unknown;
}

export interface CapabilitiesResponse {
  api_version: number;
  auth_mode: 'local_token' | 'external' | string;
  principal: PrincipalInfo;
  quota: QuotaSnapshot | null;
  compute_profiles: ComputeProfile[];
  features: CapabilitiesFeatures;
}
