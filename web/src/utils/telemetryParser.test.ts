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
import { parseTelemetryLines } from './telemetryParser';

const log = (message: string, level = 'INFO') =>
  `2026-12-01 10:00:00 - gbench.cli - ${level} - ${message}`;

const RUNNING = log('Running Speculative Decoding / MTP benchmark...');
const LAUNCH = log('Launching managed vLLM server for specdec: vllm serve org/model');
const SAVED = log('Saved specdec results to /tmp/specdec_model.json');
const parse = (lines: string[]) => parseTelemetryLines(lines, 'specdec');

describe('telemetryParser eval progress', () => {
  const progress = '[mmlu] progress: 60/120 (50.0%) | elapsed 30s | 2.00/s | eta 30s';
  const bar = 'Eval [MMLU]:  75%|####  | 90/120 [00:45<00:15]';

  it.each([
    ['plain log', log(progress), 60],
    ['bar followed by a log', `${bar} ${progress}`, 60],
    ['log followed by a bar', `${progress}\r${bar}`, 90],
    ['long sequence of redraws', bar.repeat(150) + progress, 60],
  ] as const)('uses the last update in a %s', (_, line, completed) => {
    const { stage } = parseTelemetryLines([line], 'evals');
    expect(stage.detail).toBe('MMLU');
    expect(stage.sampleProgress).toEqual({ label: 'MMLU', completed, total: 120 });
  });

  it('keeps the original bar label when a long message follows it', () => {
    const line = bar.replace('MMLU', 'MySuite.v2') + 'x'.repeat(20000);
    const { stage } = parseTelemetryLines([line], 'evals');
    expect(stage.sampleProgress).toEqual({ label: 'MySuite.v2', completed: 90, total: 120 });
  });

  it('waits for suite completion even after the final sample', () => {
    const lines = [log('[mmlu] progress: 120/120 (100.0%) | elapsed 60s | 2.00/s | eta 0s')];
    const parsed = parseTelemetryLines(lines, 'evals');
    expect(parsed.stage.sampleProgress?.completed).toBe(120);
    expect(parsed.completedSuites).toEqual([]);
    const saved = log('Saved MMLU evaluation traces to /tmp/eval_mmlu_model.json');
    const done = parseTelemetryLines([...lines, saved], 'evals');
    expect(done.completedSuites).toEqual(['mmlu']);
  });

  it('keeps the pool stage when a worker logs its own progress', () => {
    const start = log('[pool] mmlu started (pid 123, 0 running beside it)');
    const worker = log('Running eval: MMLU');
    const { stage } = parseTelemetryLines([progress, start, worker, bar, log(progress)], 'evals');
    expect(stage).toEqual(parseTelemetryLines([start], 'evals').stage);
  });
});

describe('telemetryParser SpecDec', () => {
  it.each([
    [RUNNING, 'Running'],
    [log('Running paired autoregressive baseline (no speculative decoding)'), 'Paired baseline'],
    [LAUNCH, 'Starting vLLM server'],
    [log("Auto-detected speculative decoding algorithm 'eagle3' from draft"), 'Detected eagle3'],
    [SAVED, 'Complete'],
  ])('maps "%s" to its stage', (line, detail) => {
    const { stage } = parse([line]);
    expect(stage.pillar).toBe('specdec');
    expect(stage.detail).toBe(detail);
  });

  it('shows one milestone for a repeated result notification', () => {
    const parsed = parse([SAVED, SAVED]);
    expect(parsed.milestones.filter((m) => m.level === 'success')).toHaveLength(1);
  });

  it('counts a failure and reports its message', () => {
    const parsed = parse([
      LAUNCH,
      log('specdec for org/model failed: CUDA out of memory', 'ERROR'),
    ]);
    expect(parsed.errorCount).toBe(1);
    expect(parsed.latestError).toContain('CUDA out of memory');
  });

  it.each([
    // Every request came back empty: the configuration failed with no request errors.
    'Serving config produced no usable latency samples for m batch=8 mm=False: ' +
      'all requests returned EMPTY (0-token) completions (ok=0, empty=64, error=0).',
    'Eval mmlu failed: HTTP 500 error from the endpoint',
  ])('counts the ERROR line "%s"', (message) => {
    const parsed = parse([log(message, 'ERROR')]);
    expect(parsed.errorCount).toBe(1);
    expect(parsed.latestError).toBe(message);
    expect(parsed.milestones.map((m) => m.level)).toEqual(['error']);
  });

  it('does not count an INFO line that reports zero errors', () => {
    expect(parse([log('64 ok, 0 errors')]).errorCount).toBe(0);
  });

  it('ignores malformed lines and tolerates a result before its start line', () => {
    const parsed = parse(['', '   ', '{not a log line', 'x'.repeat(20000), SAVED, RUNNING]);
    expect(parsed.errorCount).toBe(0);
    expect(parsed.stage.detail).toBe('Running');
    expect(parsed.completedSuites).toEqual([]);
  });

  it('leaves eval telemetry unchanged', () => {
    const parsed = parseTelemetryLines(
      [log('Running eval: mmlu'), log('Completed eval: mmlu')],
      'evals',
    );
    expect(parsed.stage.pillar).toBe('evals');
    expect(parsed.completedSuites).toEqual(['mmlu']);
  });
});

describe('telemetryParser --skip-existing', () => {
  const dir = '/results/12-01-100000';

  it('lists each reused suite under its full name', () => {
    const parsed = parseTelemetryLines(
      ['arc_challenge', 'arc_easy', 'gsm8k'].map((suite) =>
        log(
          `Skipping ${suite.toUpperCase()} (reusing ${dir}/eval_${suite}_m_hf.json: ` +
            'same run configuration)',
        ),
      ),
      'evals',
    );
    expect(parsed.completedSuites).toEqual(['arc_challenge', 'arc_easy', 'gsm8k']);
  });

  it.each([
    log(
      `--skip-existing: not reusing ${dir}/eval_arc_easy_m_hf.json: ` +
        'run_shape differs in max_output_tokens',
    ),
    log(
      `--skip-existing: cannot read ${dir}/eval_arc_easy_m_hf.json (bad JSON); not reusing it`,
      'WARNING',
    ),
  ])('does not list a suite whose earlier result was rejected: %s', (line) => {
    expect(parseTelemetryLines([line], 'evals').completedSuites).toEqual([]);
  });
});
