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

import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  CapabilitiesResponse,
  CatalogResponse,
  HardwareResponse,
  JobSpec,
} from '../types/gbench';
import { createDefaultJobSpec } from '../utils/cliPreview';
import { SubmitView } from './SubmitView';

vi.mock('../api/client', () => ({
  ApiError: class extends Error {},
  createJob: vi.fn(),
  dryRunJob: vi.fn(),
  preflightJob: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const noop = () => {};

function makeCatalog(): CatalogResponse {
  return {
    pillars: [
      { id: 'general', title: 'General', label: 'General', suites: ['mmlu'] },
      { id: 'coding', title: 'Coding', label: 'Coding', suites: ['swe_bench'] },
    ],
    suites: [
      {
        name: 'mmlu',
        pillar: 'general',
        pillar_title: 'General',
        named_only: false,
        tool_calling: false,
        requires_image: false,
        sandboxed: false,
        per_task_network: false,
        categories: [],
        canonical_sync: {},
      },
      {
        name: 'swe_bench',
        pillar: 'coding',
        pillar_title: 'Coding',
        named_only: false,
        tool_calling: false,
        requires_image: false,
        sandboxed: true,
        per_task_network: false,
        categories: [],
        canonical_sync: {},
      },
    ],
    builtin_all_count: 2,
    pt_suites: ['mmlu'],
    safety_suites: [],
    audio_suites: [],
    total_suites_count: 2,
    named_only_suites: [],
    campaigns: {},
    eval_categories: {},
    golden_tasks: [],
    default_gemmaclaw_commit: 'abc',
    presets: ['default', 'quick'],
    datasets: ['random'],
    stress_certify_modes: ['auto'],
  };
}

function makeCapabilities(managedCompute: boolean): CapabilitiesResponse {
  return {
    api_version: 1,
    auth_mode: 'external',
    principal: { id: 'u1', roles: [], badges: [] },
    quota: null,
    compute_profiles: [],
    features: {
      managed_compute: managedCompute,
      local_serving: true,
      remote_only: false,
    },
  };
}

function makeHardware(recommendedSandboxes: number | null = null): HardwareResponse {
  return {
    hardware: {
      gpus: 8,
      gpus_idle: 8,
      gpu_total_vram_gb: 640,
      gpu_free_vram_gb: 640,
      gpu_idle_free_vram_gb: 640,
      gpu_idle_total_vram_gb: 640,
      cpu_cores: 64,
      ram_total_gb: 512,
      ram_available_gb: 512,
      docker: true,
      docker_networks: null,
      gpu_inventory: [],
      nvidia_smi_available: false,
      recommended: {
        num_gpus: 1,
        sandboxes: recommendedSandboxes,
        reasons: {},
      },
    },
    leases: [],
    paused: false,
    gcs: { configured: false, available: false, bucket: null, prefix: '' },
  };
}

function control(flag: string): HTMLInputElement | null {
  const label = screen.queryByText(flag, { selector: 'label' });
  return label?.parentElement?.parentElement?.querySelector('input, select') ?? null;
}

function Harness({
  initial,
  managedCompute = true,
  catalog = makeCatalog(),
  hardwareData = null,
}: {
  initial: JobSpec;
  managedCompute?: boolean;
  catalog?: CatalogResponse | null;
  hardwareData?: HardwareResponse | null;
}) {
  const [spec, setSpec] = useState(initial);
  return (
    <SubmitView
      spec={spec}
      onChange={setSpec}
      catalog={catalog}
      capabilities={makeCapabilities(managedCompute)}
      hardwareData={hardwareData}
      onEnqueued={noop}
    />
  );
}

describe('SubmitView managed compute Servers and required markers', () => {
  it('hides Servers input when managed_compute is false or mode is not evals', () => {
    render(<Harness initial={createDefaultJobSpec('evals')} managedCompute={false} />);
    expect(control('Servers')).toBeNull();
    expect(control('--num-gpus *')).not.toBeNull();
    cleanup();

    render(<Harness initial={createDefaultJobSpec('performance')} managedCompute={true} />);
    expect(control('Servers')).toBeNull();
  });

  it('hides Servers input in remote endpoint mode even with managed_compute', () => {
    render(
      <Harness
        initial={{
          ...createDefaultJobSpec('evals'),
          remote_endpoint: 'http://127.0.0.1:8000/v1',
          tokenizer: 'google/gemma-4-E4B-it',
        }}
        managedCompute={true}
      />,
    );
    expect(control('Servers')).toBeNull();
  });

  it('renders Servers input, per-server GPU label, and live total-GPU summary in managed evals', () => {
    render(<Harness initial={createDefaultJobSpec('evals')} managedCompute={true} />);

    expect(control('--num-gpus (per server) *')).not.toBeNull();
    const serversInput = control('Servers');
    expect(serversInput).not.toBeNull();
    expect(serversInput?.placeholder).toBe('1');
    expect(serversInput?.min).toBe('1');
    expect(serversInput?.max).toBe('64');

    expect(screen.getByRole('status').textContent).toContain('1 server × 1 GPU = 1 GPU total');

    fireEvent.change(serversInput!, { target: { value: '4' } });
    expect(screen.getByRole('status').textContent).toContain('4 servers × 1 GPU = 4 GPUs total');

    const gpusInput = control('--num-gpus (per server) *')!;
    fireEvent.change(gpusInput, { target: { value: '2' } });
    expect(screen.getByRole('status').textContent).toContain('4 servers × 2 GPUs = 8 GPUs total');
  });

  it('keeps --eval-concurrency and --sandboxes auto when managed_compute is false or remote', () => {
    render(
      <Harness
        initial={createDefaultJobSpec('evals')}
        managedCompute={false}
        hardwareData={makeHardware(4)}
      />,
    );
    expect(control('--eval-concurrency')?.placeholder).toBe('auto');
    expect(control('--eval-concurrency')?.getAttribute('aria-required')).toBeNull();
    expect(control('--sandboxes (Docker)')?.placeholder).toBe('rec: 4');
    expect(control('--sandboxes (Docker)')?.getAttribute('aria-required')).toBeNull();
    cleanup();

    render(
      <Harness
        initial={{
          ...createDefaultJobSpec('evals'),
          remote_endpoint: 'http://127.0.0.1:8000/v1',
          tokenizer: 'google/gemma-4-E4B-it',
        }}
        managedCompute={true}
      />,
    );
    expect(control('--eval-concurrency')?.placeholder).toBe('auto');
    expect(control('--sandboxes (Docker)')?.placeholder).toBe('auto');
  });

  it('marks both --eval-concurrency and --sandboxes required when evals is empty or "all"', () => {
    render(
      <Harness
        initial={createDefaultJobSpec('evals')}
        managedCompute={true}
        hardwareData={makeHardware(4)}
      />,
    );
    const conc = control('--eval-concurrency *')!;
    const sandboxes = control('--sandboxes (Docker) *')!;
    expect(conc).not.toBeNull();
    expect(conc.placeholder).toBe('required');
    expect(conc.getAttribute('aria-required')).toBe('true');
    expect(conc.className).toContain('border-[var(--amber)]');

    expect(sandboxes).not.toBeNull();
    expect(sandboxes.placeholder).toBe('required (rec: 4)');
    expect(sandboxes.getAttribute('aria-required')).toBe('true');
    expect(sandboxes.className).toContain('border-[var(--amber)]');

    fireEvent.change(conc, { target: { value: '8' } });
    expect(conc.className).not.toContain('border-[var(--amber)]');
  });

  it('marks only --eval-concurrency required for non-sandboxed or pt suites', () => {
    render(
      <Harness
        initial={{ ...createDefaultJobSpec('evals'), evals: ['mmlu'] }}
        managedCompute={true}
      />,
    );
    expect(control('--eval-concurrency *')?.placeholder).toBe('required');
    expect(control('--eval-concurrency *')?.getAttribute('aria-required')).toBe('true');
    expect(control('--sandboxes (Docker)')?.placeholder).toBe('auto');
    expect(control('--sandboxes (Docker)')?.getAttribute('aria-required')).toBeNull();
    cleanup();

    render(
      <Harness
        initial={{ ...createDefaultJobSpec('evals'), evals: ['pt'] }}
        managedCompute={true}
      />,
    );
    expect(control('--eval-concurrency *')).not.toBeNull();
    expect(control('--sandboxes (Docker)')).not.toBeNull();
  });

  it('marks only --sandboxes required when only sandboxed suites are selected', () => {
    render(
      <Harness
        initial={{ ...createDefaultJobSpec('evals'), evals: ['swe_bench'] }}
        managedCompute={true}
      />,
    );
    expect(control('--eval-concurrency')?.placeholder).toBe('auto');
    expect(control('--eval-concurrency')?.getAttribute('aria-required')).toBeNull();
    expect(control('--sandboxes (Docker) *')?.placeholder).toBe('required');
    expect(control('--sandboxes (Docker) *')?.getAttribute('aria-required')).toBe('true');
  });
});
