import { useMemo, useState } from 'react';
import {
  Box,
  ChevronDown,
  ChevronRight,
  Container,
  Lock,
  Network,
  Search,
  Wrench,
  AlertTriangle,
} from 'lucide-react';
import type { CatalogResponse, SuiteCatalogItem } from '../types/gbench';
import { FieldHelp } from './FieldHelp';

interface SuitePickerProps {
  catalog: CatalogResponse;
  selectedEvals: string[];
  onChange: (next: string[]) => void;
  excludeNc?: boolean;
  excludeGated?: boolean;
  excludeUndeclared?: boolean;
  onExcludeChange?: (patch: {
    exclude_nc?: boolean;
    exclude_gated?: boolean;
    exclude_undeclared?: boolean;
  }) => void;
}

type SuiteFilter =
  | 'all'
  | 'tools'
  | 'image'
  | 'sandboxed'
  | 'network'
  | 'named_only'
  | 'non_commercial'
  | 'gated'
  | 'undeclared';

export function SuitePicker({
  catalog,
  selectedEvals,
  onChange,
  excludeNc = false,
  excludeGated = false,
  excludeUndeclared = false,
  onExcludeChange,
}: SuitePickerProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<SuiteFilter>('all');
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});

  const suiteByName = useMemo(() => {
    const map = new Map<string, SuiteCatalogItem>();
    for (const s of catalog.suites) {
      map.set(s.name, s);
    }
    return map;
  }, [catalog.suites]);

  const isAllSelected = selectedEvals.includes('all');
  const isAudioSelected = selectedEvals.includes('audio');
  const isPtSelected = selectedEvals.includes('pt');
  const isSafetySelected = selectedEvals.includes('safety');
  const selectedSet = useMemo(() => new Set(selectedEvals), [selectedEvals]);
  const audioSuites = useMemo(() => catalog.audio_suites ?? [], [catalog.audio_suites]);
  const ptSuites = useMemo(() => catalog.pt_suites ?? [], [catalog.pt_suites]);
  const safetySuites = useMemo(() => catalog.safety_suites ?? [], [catalog.safety_suites]);

  const effectiveSelectedNames = useMemo(() => {
    const out = new Set<string>();
    for (const token of selectedEvals) {
      if (token === 'all') {
        for (const s of catalog.suites) {
          if (!s.named_only) out.add(s.name);
        }
      } else if (token === 'audio') {
        for (const n of audioSuites) out.add(n);
      } else if (token === 'pt') {
        for (const n of ptSuites) out.add(n);
      } else if (token === 'safety') {
        for (const n of safetySuites) out.add(n);
      } else {
        out.add(token);
      }
    }
    return out;
  }, [selectedEvals, catalog.suites, audioSuites, ptSuites, safetySuites]);

  const matchingSuites = useMemo(() => {
    const q = query.trim().toLowerCase();
    return new Set(
      catalog.suites
        .filter((s) => {
          if (filter === 'tools' && !s.tool_calling) return false;
          if (filter === 'image' && !s.requires_image) return false;
          if (filter === 'sandboxed' && !s.sandboxed) return false;
          if (filter === 'network' && !s.per_task_network) return false;
          if (filter === 'named_only' && !s.named_only) return false;
          if (filter === 'non_commercial' && s.license_tier !== 'non-commercial') return false;
          if (filter === 'gated' && !s.gated) return false;
          if (filter === 'undeclared' && s.license_tier !== 'undeclared') return false;
          if (!q) return true;
          return (
            s.name.toLowerCase().includes(q) ||
            s.pillar.toLowerCase().includes(q) ||
            (s.license_id ?? '').toLowerCase().includes(q)
          );
        })
        .map((s) => s.name),
    );
  }, [catalog.suites, filter, query]);

  function toggleSuite(name: string) {
    if (isAllSelected || isAudioSelected || isPtSelected || isSafetySelected) {
      const next = new Set(effectiveSelectedNames);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      onChange(Array.from(next));
      return;
    }
    if (selectedSet.has(name)) {
      onChange(selectedEvals.filter((s) => s !== name));
    } else {
      onChange([...selectedEvals, name]);
    }
  }

  function togglePillar(suitesInPillar: string[], select: boolean) {
    if (isAllSelected || isAudioSelected || isPtSelected || isSafetySelected) {
      const base = new Set(effectiveSelectedNames);
      if (select) {
        for (const n of suitesInPillar) {
          if (!suiteByName.get(n)?.named_only || base.has(n)) base.add(n);
        }
      } else {
        for (const n of suitesInPillar) base.delete(n);
      }
      onChange(Array.from(base));
      return;
    }
    const next = new Set(selectedEvals);
    if (select) {
      for (const n of suitesInPillar) {
        if (!suiteByName.get(n)?.named_only) next.add(n);
      }
    } else {
      for (const n of suitesInPillar) next.delete(n);
    }
    onChange(Array.from(next));
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="w-3.5 h-3.5 text-[var(--ink-muted)] absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={`Search ${catalog.total_suites_count} suites across ${catalog.pillars.length} pillars…`}
            className="input-instrument w-full pl-8 pr-3 py-1.5 rounded text-xs"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => onChange(['all'])}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border cursor-pointer ${
              isAllSelected
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                : 'panel-elevated hover:border-[var(--border-strong)]'
            }`}
          >
            Select All Built-In ({catalog.builtin_all_count})
          </button>
          <button
            type="button"
            onClick={() => onChange(['safety'])}
            title={`Select the --evals safety preset (${safetySuites.length} Pillar 7 Safety & Alignment suites; excludes cybergym)`}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border cursor-pointer ${
              isSafetySelected && selectedEvals.length === 1
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                : 'panel-elevated hover:border-[var(--border-strong)]'
            }`}
          >
            Safety ({safetySuites.length})
          </button>
          <button
            type="button"
            onClick={() => onChange(['pt'])}
            title={`Select the --evals pt pretraining preset (${ptSuites.length} suites: all Pillar 8 base-model suites plus mmlu and wmdp)`}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border cursor-pointer ${
              isPtSelected && selectedEvals.length === 1
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                : 'panel-elevated hover:border-[var(--border-strong)]'
            }`}
          >
            Pretraining ({ptSuites.length})
          </button>
          {audioSuites.length > 0 && (
            <button
              type="button"
              onClick={() => onChange(['audio'])}
              title={`Select the --evals audio preset (${audioSuites.length} Pillar 9 Audio & Speech Understanding suites)`}
              className={`px-2.5 py-1 rounded text-[11px] font-mono border cursor-pointer ${
                isAudioSelected && selectedEvals.length === 1
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                  : 'panel-elevated hover:border-[var(--border-strong)]'
              }`}
            >
              Audio ({audioSuites.length})
            </button>
          )}
          <button
            type="button"
            onClick={() => onChange([])}
            title={`0 selected → CLI runs all ${catalog.builtin_all_count} built-in suites by default`}
            className="px-2.5 py-1 rounded text-[11px] font-mono panel-elevated hover:border-[var(--border-strong)] cursor-pointer"
          >
            Deselect All
          </button>
          <FieldHelp
            title="--evals Suite Selection"
            text={`Select individual suites, whole pillars, or quick presets: all ${catalog.builtin_all_count} built-in suites (--evals all), Safety (${safetySuites.length} Pillar 7 suites via --evals safety), Pretraining (${ptSuites.length} base-model suites via --evals pt), or Audio (${audioSuites.length} Pillar 9 speech and audio suites via --evals audio). Leaving 0 explicitly selected defaults to all ${catalog.builtin_all_count} built-in suites. Named-only suites (${catalog.named_only_suites.length} suites including host/token prerequisites, Pillar 8 base-model PT suites, and Pillar 9 audio suites) run only when explicitly selected or included in a preset.`}
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        {(
          [
            ['all', 'All'],
            ['tools', 'Tool-Calling'],
            ['image', 'Docker Image'],
            ['sandboxed', 'Sandboxed'],
            ['network', 'Per-Task Network'],
            ['named_only', 'Named-Only'],
            ['non_commercial', 'NC'],
            ['gated', 'Gated'],
            ['undeclared', 'Undeclared'],
          ] as Array<[SuiteFilter, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setFilter(key)}
            className={`px-2 py-0.5 rounded text-[11px] font-mono border cursor-pointer ${
              filter === key
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                : 'panel-inset text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            {label}
          </button>
        ))}
        <span className="ml-auto text-[11px] font-mono text-[var(--ink-secondary)]">
          {isAllSelected ? (
            <>
              Selected:{' '}
              <strong className="text-[var(--ink-primary)]">
                all ({catalog.builtin_all_count})
              </strong>
            </>
          ) : effectiveSelectedNames.size === 0 ? (
            <span className="text-[var(--amber)]">
              0 selected → CLI runs all {catalog.builtin_all_count} built-in suites by default
            </span>
          ) : (
            <>
              Selected:{' '}
              <strong className="text-[var(--ink-primary)]">
                {effectiveSelectedNames.size}
              </strong>
            </>
          )}
        </span>
      </div>

      {onExcludeChange && (
        <div className="flex flex-wrap items-center gap-3 px-2.5 py-1.5 rounded panel-inset text-[11px] font-mono">
          <span className="text-[var(--ink-secondary)]">License guards:</span>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={excludeNc}
              onChange={(e) => onExcludeChange({ exclude_nc: e.target.checked })}
              className="accent-[var(--accent)]"
            />
            --exclude-nc
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={excludeGated}
              onChange={(e) => onExcludeChange({ exclude_gated: e.target.checked })}
              className="accent-[var(--accent)]"
            />
            --exclude-gated
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={excludeUndeclared}
              onChange={(e) => onExcludeChange({ exclude_undeclared: e.target.checked })}
              className="accent-[var(--accent)]"
            />
            --exclude-undeclared
          </label>
          <FieldHelp
            title="License and Gating Guards"
            text="Filter out suites before execution based on upstream dataset license and access status. --exclude-nc drops non-commercial datasets (cc-by-nc-*). --exclude-gated drops gated or private datasets that require Hugging Face approval. --exclude-undeclared drops datasets without a declared SPDX license."
          />
        </div>
      )}

      <div className="space-y-2">
        {catalog.pillars.map((pillar) => {
          const visibleSuites = pillar.suites.filter((s) => matchingSuites.has(s));
          if (visibleSuites.length === 0) return null;
          const isCollapsed = Boolean(collapsed[pillar.id]);
          const selectedInPillar = pillar.suites.filter((s) =>
            effectiveSelectedNames.has(s),
          ).length;

          return (
            <div key={pillar.id} className="panel-inset rounded overflow-hidden">
              <div className="px-3 py-2 flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-elevated)]/60">
                <button
                  type="button"
                  onClick={() =>
                    setCollapsed((prev) => ({ ...prev, [pillar.id]: !isCollapsed }))
                  }
                  className="flex items-center gap-2 min-w-0 text-left text-xs font-semibold tracking-tight cursor-pointer"
                >
                  {isCollapsed ? (
                    <ChevronRight className="w-3.5 h-3.5 shrink-0 text-[var(--ink-secondary)]" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[var(--ink-secondary)]" />
                  )}
                  <span>{pillar.title}</span>
                  <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
                    ({selectedInPillar}/{pillar.suites.length})
                  </span>
                </button>
                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => togglePillar(pillar.suites, true)}
                    className="px-2 py-0.5 rounded text-[10px] font-mono panel-surface hover:border-[var(--border-strong)] whitespace-nowrap cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => togglePillar(pillar.suites, false)}
                    className="px-2 py-0.5 rounded text-[10px] font-mono panel-surface hover:border-[var(--border-strong)] whitespace-nowrap cursor-pointer"
                  >
                    Deselect All
                  </button>
                </div>
              </div>

              {!isCollapsed && (
                <div className="p-2.5 grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-1.5">
                  {visibleSuites.map((name) => {
                    const meta = suiteByName.get(name);
                    const checked = effectiveSelectedNames.has(name);
                    const isExcludedByGuard = Boolean(
                      (excludeNc && meta?.license_tier === 'non-commercial') ||
                        (excludeGated && meta?.gated) ||
                        (excludeUndeclared && meta?.license_tier === 'undeclared'),
                    );
                    const sync = meta?.canonical_sync as
                      | { status?: string; synced?: string }
                      | undefined;
                    const licenseNote = meta?.license_id
                      ? `License: ${meta.license_id} (${meta.license_tier ?? 'undeclared'})${meta.gated ? ', gated' : ''}`
                      : '';
                    return (
                      <label
                        key={name}
                        className={`flex flex-wrap items-center min-w-0 overflow-hidden gap-x-2 gap-y-1.5 px-2.5 py-1.5 rounded border text-xs cursor-pointer transition-colors ${
                          isExcludedByGuard
                            ? 'panel-surface border-[var(--border-hairline)] text-[var(--ink-muted)] opacity-55 line-through'
                            : checked
                              ? 'bg-[var(--accent-soft)] border-[var(--accent)]/50 text-[var(--ink-primary)]'
                              : 'panel-surface border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                        }`}
                        title={
                          [
                            licenseNote,
                            sync?.status === 'reconciled'
                              ? `Canonical sync: ${sync.synced ?? 'reconciled'}`
                              : '',
                            isExcludedByGuard ? 'Excluded by active license guard' : '',
                          ]
                            .filter(Boolean)
                            .join(' | ') || 'Click to toggle suite'
                        }
                      >
                        <div className="flex items-center gap-2 min-w-0 max-w-full shrink-0">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleSuite(name)}
                            className="accent-[var(--accent)] rounded shrink-0"
                          />
                          <span className="font-mono text-[11px] truncate">{name}</span>
                        </div>

                        <div className="flex flex-wrap items-center gap-1 ml-auto shrink-0 max-w-full">
                          {meta?.tool_calling && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)]"
                              title="Requires --tool-call-parser on local server"
                            >
                              <Wrench className="w-2.5 h-2.5" />
                              tools
                            </span>
                          )}
                          {meta?.requires_image && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--bg-elevated)] text-[var(--ink-secondary)] border border-[var(--border-hairline)]"
                              title="Requires Docker and a local harness/evaluator image (see docs/evals/toolchains.md)"
                            >
                              <Container className="w-2.5 h-2.5" />
                              image
                            </span>
                          )}
                          {meta?.sandboxed && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--bg-elevated)] text-[var(--ink-secondary)] border border-[var(--border-hairline)]"
                              title="Per-task sandbox concurrency governed by --sandboxes"
                            >
                              <Box className="w-2.5 h-2.5" />
                              sandbox
                            </span>
                          )}
                          {meta?.per_task_network && (
                            <span
                              className="inline-flex items-center px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)]"
                              title="Creates 1 Docker network per concurrent sandbox"
                            >
                              <Network className="w-2.5 h-2.5" />
                            </span>
                          )}
                          {meta?.license_tier === 'non-commercial' && (
                            <span
                              className="inline-flex items-center px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--rose-soft)] text-[var(--rose)]"
                              title={`Non-commercial license (${meta.license_id ?? 'cc-by-nc'})`}
                            >
                              NC
                            </span>
                          )}
                          {meta?.license_tier === 'copyleft' && (
                            <span
                              className="inline-flex items-center px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)]"
                              title={`Copyleft license (${meta.license_id ?? 'gpl'})`}
                            >
                              GPL
                            </span>
                          )}
                          {meta?.gated && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)]"
                              title="Gated or restricted upstream dataset"
                            >
                              <Lock className="w-2.5 h-2.5" />
                              gated
                            </span>
                          )}
                          {meta?.named_only && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1 py-0.5 rounded text-[10px] font-mono bg-[var(--rose-soft)] text-[var(--rose)]"
                              title="Excluded from --evals all; runs only when explicitly selected"
                            >
                              <AlertTriangle className="w-2.5 h-2.5" />
                              named
                            </span>
                          )}
                        </div>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
