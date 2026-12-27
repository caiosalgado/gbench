// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import { describe, expect, it } from 'vitest';
import type { JobSpec } from '../types/gbench';
import {
  buildCliTokens,
  clientSideSpecWarnings,
  createDefaultJobSpec,
  sanitizeSpecForMode,
} from './cliPreview';

const specdec = (over: Partial<JobSpec> = {}): JobSpec => ({
  ...createDefaultJobSpec('specdec'),
  ...over,
});

describe('cliPreview SpecDec', () => {
  it('serializes a full local SpecDec configuration', () => {
    const tokens = buildCliTokens(
      sanitizeSpecForMode(
        specdec({
          specdec_algorithm: 'eagle3',
          draft_model: 'org/draft',
          draft_length: [3, 5],
          specdec_dataset: 'speed',
          specdec_speed_split: 'throughput_8k',
          specdec_concurrency: [1, 4],
          specdec_limit: 25,
          specdec_verify_golden: true,
          specdec_no_baseline: true,
          eval_thinking: true,
        }),
      ),
    );
    expect(tokens).toEqual(
      expect.arrayContaining([
        '--specdec-only',
        '--specdec-algorithm=eagle3',
        '--draft-model=org/draft',
        '--specdec-dataset=speed',
        '--specdec-speed-split=throughput_8k',
        '--specdec-limit=25',
        '--specdec-verify-golden',
        '--specdec-no-baseline',
        '--eval-thinking',
      ]),
    );
    expect(tokens.join(' ')).toContain('--draft-length 3 5');
    expect(tokens.join(' ')).toContain('--specdec-concurrency 1 4');
  });

  it('omits draft length for a baseline and dataset options that do not apply', () => {
    const tokens = buildCliTokens(sanitizeSpecForMode(specdec())).join(' ');
    expect(tokens).not.toContain('--draft-length');
    expect(tokens).not.toContain('--specdec-speed-split');
    expect(tokens).not.toContain('--specdec-random-isl');
  });

  it('keeps explicit zero values and omits unset optional values', () => {
    const tokens = buildCliTokens(
      sanitizeSpecForMode(specdec({ specdec_warmup: 0, temperature: 0, specdec_limit: null })),
    ).join(' ');
    expect(tokens).toContain('--specdec-warmup=0');
    expect(tokens).toContain('--temperature=0.0');
    expect(tokens).not.toContain('--specdec-limit');
  });

  it.each(['performance', 'evals', 'golden', 'quality'] as const)(
    'resets SpecDec fields to defaults when switching to %s',
    (mode) => {
      const next = sanitizeSpecForMode(
        specdec({
          mode,
          specdec_algorithm: 'eagle3',
          draft_model: 'org/draft',
          draft_length: [4, 5],
          tp_size: 4,
          ep_size: 2,
        }),
      );
      expect(next).toMatchObject({
        specdec_algorithm: null,
        draft_model: null,
        draft_length: 3,
        tp_size: null,
        ep_size: null,
      });
      expect(buildCliTokens(next).join(' ')).not.toMatch(/specdec|draft|--tp-size|--ep-size/);
    },
  );

  it.each(['performance', 'evals', 'golden', 'quality'] as const)(
    'drops %s-only fields when switching to SpecDec',
    (from) => {
      const next = sanitizeSpecForMode({
        ...createDefaultJobSpec(from),
        mode: 'specdec',
        campaigns: ['agentic'],
        evals: ['mmlu'],
        golden_tasks: ['task-1'],
        scenarios: ['scenario-1'],
        stress_test: true,
      });
      expect(next).toMatchObject({
        campaigns: [],
        evals: [],
        golden_tasks: [],
        scenarios: [],
        stress_test: false,
        evals_only: false,
        golden_only: false,
        quality_only: false,
      });
    },
  );

  it('clears local serving fields for a remote endpoint', () => {
    const remote = sanitizeSpecForMode(
      specdec({
        remote_endpoint: 'http://127.0.0.1:8000/v1',
        tokenizer: 'org/model',
        num_gpus: 4,
        tool_call_parser: 'gemma4',
      }),
    );
    expect(remote).toMatchObject({ num_gpus: null, tool_call_parser: null });
    expect(buildCliTokens(remote).join(' ')).not.toContain('--num-gpus');
  });

  it.each(['eagle', 'eagle3', 'dflash', 'dspark', 'draft_model'] as const)(
    'warns when %s has no draft model',
    (specdec_algorithm) => {
      const warnings = clientSideSpecWarnings(specdec({ specdec_algorithm }), null);
      expect(warnings.join(' ')).toContain('--draft-model');
    },
  );

  it('warns about Golden verification without a tool parser only for local runs', () => {
    const local = specdec({ specdec_algorithm: 'ngram', specdec_verify_golden: true });
    expect(clientSideSpecWarnings(local, null).join(' ')).toContain('--tool-call-parser');
    const remote = {
      ...local,
      remote_endpoint: 'http://127.0.0.1:8000/v1',
      tokenizer: 'org/model',
    };
    expect(clientSideSpecWarnings(remote, null)).toEqual([]);
  });
});

describe('cliPreview num_servers', () => {
  it('defaults num_servers to null and never emits --num-servers in CLI preview', () => {
    const def = createDefaultJobSpec('evals');
    expect(def.num_servers).toBeNull();

    const withServers: JobSpec = {
      ...def,
      num_gpus: 2,
      num_servers: 4,
      evals: ['mmlu'],
    };
    const tokens = buildCliTokens(withServers);
    expect(tokens).toContain('--num-gpus=2');
    expect(tokens.join(' ')).not.toContain('--num-servers');
  });

  it('clears num_servers on remote endpoint or non-evals mode sanitization', () => {
    const evalLocal = sanitizeSpecForMode({
      ...createDefaultJobSpec('evals'),
      num_servers: 4,
    });
    expect(evalLocal.num_servers).toBe(4);

    const remote = sanitizeSpecForMode({
      ...createDefaultJobSpec('evals'),
      remote_endpoint: 'http://127.0.0.1:8000/v1',
      num_servers: 4,
    });
    expect(remote.num_servers).toBeNull();

    const perf = sanitizeSpecForMode({
      ...createDefaultJobSpec('performance'),
      num_servers: 4,
    });
    expect(perf.num_servers).toBeNull();
  });
});
