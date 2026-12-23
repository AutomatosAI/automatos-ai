'use client'

/**
 * PRD-311 Wave 1 — choose which enabled workspace telemetry datasources this agent can access.
 *
 * Mirrors `AgentModulesSection` (PRD-297): reads workspace telemetry datasources via
 * `useTelemetryDatasourcesCatalog()`, flows changes into the shared settings draft
 * (`telemetry_datasources`, saved under `configuration.telemetry_datasources`), keeps stale
 * disabled/removed grants visible so they can be unchecked, and enforces `canManage` for new grants.
 * PRD-315 6.4: a card that opens and closes; closed, its line says how many are on and which.
 */
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { Checkbox } from '@/components/ui/checkbox'
import { useTelemetryDatasourcesCatalog } from '@/hooks/use-telemetry-datasources-catalog'
import type { TelemetryDatasource } from '@/lib/api/datasources'
import {
  TELEMETRY_DS_AUTO_NOTE,
  TELEMETRY_DS_DISABLED_BADGE,
  TELEMETRY_DS_EMPTY,
  TELEMETRY_DS_HINT,
  TELEMETRY_DS_LIMIT,
  TELEMETRY_DS_LOAD_ERROR,
  TELEMETRY_DS_LOADING,
  TELEMETRY_DS_MANAGE_NOTE,
  TELEMETRY_DS_TITLE,
  TELEMETRY_DS_UNAVAILABLE_BADGE,
  onOfNamed,
  telemetryDsLimitNote,
} from './tools-copy'

export interface AgentTelemetryDatasourcesSectionProps {
  readonly selectedIds: readonly string[]
  readonly onChange: (next: string[]) => void
  readonly readOnly: boolean
  readonly isAuto?: boolean
  readonly opening: CardOpening
  /** The choice is not as it was last saved. */
  readonly unsaved?: boolean
}

interface DatasourceOption {
  readonly id: string
  readonly name: string
  readonly engine: string | null
  readonly scopeSummary: string
  readonly isEnabled: boolean
  readonly allowAgentRead: boolean | null
  readonly staleBadge: string | null
}

function toggleDatasource(selected: readonly string[], id: string, checked: boolean, limit: number): string[] {
  if (checked) {
    if (selected.includes(id) || selected.length >= limit) return [...selected]
    return [...selected, id]
  }
  return selected.filter((item) => item !== id)
}

function scopeSummaryOf(ds: TelemetryDatasource): string {
  return ds.tenant_values.length > 0 ? `${ds.tenant_label}: ${ds.tenant_values.join(', ')}` : ds.tenant_label
}

function optionsFrom(rows: readonly TelemetryDatasource[], selectedIds: readonly string[]): DatasourceOption[] {
  const byId = new Map(rows.map((row) => [row.id, row]))
  const active: DatasourceOption[] = rows
    .filter((row) => row.is_enabled)
    .map((row) => ({
      id: row.id,
      name: row.name,
      engine: row.engine,
      scopeSummary: scopeSummaryOf(row),
      isEnabled: true,
      allowAgentRead: row.allow_agent_read,
      staleBadge: null,
    }))
  const activeIds = new Set(active.map((opt) => opt.id))
  const stale: DatasourceOption[] = selectedIds
    .filter((id) => !activeIds.has(id))
    .map((id) => {
      const known = byId.get(id)
      return {
        id,
        name: known?.name ?? id,
        engine: known?.engine ?? null,
        scopeSummary: known ? scopeSummaryOf(known) : '',
        isEnabled: false,
        allowAgentRead: known?.allow_agent_read ?? null,
        staleBadge: known ? TELEMETRY_DS_DISABLED_BADGE : TELEMETRY_DS_UNAVAILABLE_BADGE,
      }
    })
  return [...active, ...stale]
}

function DatasourceOptionCard({
  option,
  checked,
  disabled,
  onToggle,
}: {
  readonly option: DatasourceOption
  readonly checked: boolean
  readonly disabled: boolean
  readonly onToggle: (checked: boolean) => void
}) {
  return (
    <label
      data-testid={`agent-telemetry-ds-${option.id}`}
      className={`flex items-start gap-3 rounded-lg border border-border/50 p-3 transition-colors ${
        disabled ? 'opacity-60 cursor-not-allowed' : 'cursor-pointer hover:bg-secondary/50'
      }`}
    >
      <Checkbox
        checked={checked}
        disabled={disabled}
        aria-label={option.name}
        onCheckedChange={(value) => onToggle(value === true)}
        className="mt-0.5"
      />
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-sm font-medium text-foreground truncate">{option.name}</span>
          {option.engine && (
            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] uppercase text-muted-foreground">
              {option.engine}
            </span>
          )}
          {option.staleBadge && (
            <span className="rounded bg-secondary px-1.5 py-0.5 text-[10.5px] text-warning-ink">
              {option.staleBadge}
            </span>
          )}
          {option.isEnabled && option.allowAgentRead === true && (
            <span className="rounded bg-success/10 px-1.5 py-0.5 text-[10.5px] font-medium text-success">
              Agent Q&amp;A on
            </span>
          )}
          {option.isEnabled && option.allowAgentRead === false && (
            <span className="rounded bg-muted px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
              Dashboards only (D7)
            </span>
          )}
        </div>
        {option.scopeSummary && (
          <p className="text-xs text-muted-foreground truncate">{option.scopeSummary}</p>
        )}
      </div>
    </label>
  )
}

/** The closed card's line: Auto's rule, the list's state, or how many are on and which. */
function summaryOf(options: readonly DatasourceOption[], selectedIds: readonly string[], isAuto: boolean, state: { isLoading: boolean; failed: boolean }): string {
  if (isAuto) return TELEMETRY_DS_AUTO_NOTE
  if (state.isLoading) return TELEMETRY_DS_LOADING
  if (state.failed) return TELEMETRY_DS_LOAD_ERROR
  if (options.length === 0) return TELEMETRY_DS_EMPTY
  return onOfNamed(options.filter((option) => selectedIds.includes(option.id)).map((option) => option.name), options.length)
}

export function AgentTelemetryDatasourcesSection({
  selectedIds,
  onChange,
  readOnly,
  isAuto = false,
  opening,
  unsaved = false,
}: AgentTelemetryDatasourcesSectionProps) {
  const { data: rows = [], canManage, isLoading, isError, isUnavailable = false } = useTelemetryDatasourcesCatalog()
  if (isUnavailable && selectedIds.length === 0) return null
  const options = optionsFrom(rows, selectedIds)
  const atLimit = selectedIds.length >= TELEMETRY_DS_LIMIT
  const failed = isError && !isUnavailable

  return (
    <SettingsCard
      title={TELEMETRY_DS_TITLE}
      description={<span className={`block ${READABLE_CLASS}`} data-testid="agent-telemetry-ds-hint">{TELEMETRY_DS_HINT}</span>}
      summary={summaryOf(options, selectedIds, isAuto, { isLoading, failed })}
      unsaved={unsaved}
      testId="agent-telemetry-datasources-section"
      {...opening}
    >
      <div className="space-y-3">
        {isAuto && (
          <p className="text-sm text-muted-foreground" data-testid="agent-telemetry-ds-auto-note">
            {TELEMETRY_DS_AUTO_NOTE}
          </p>
        )}
        {!readOnly && !canManage && !isAuto && (
          <p className="text-xs text-muted-foreground" data-testid="agent-telemetry-ds-manage-note">
            {TELEMETRY_DS_MANAGE_NOTE}
          </p>
        )}
        {isLoading ? (
          <p className="text-sm text-muted-foreground">{TELEMETRY_DS_LOADING}</p>
        ) : failed ? (
          <p className="text-sm text-destructive">{TELEMETRY_DS_LOAD_ERROR}</p>
        ) : options.length === 0 ? (
          <p className="text-sm text-muted-foreground" data-testid="agent-telemetry-ds-empty">
            {TELEMETRY_DS_EMPTY}
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {options.map((option) => {
              const checked = selectedIds.includes(option.id)
              const disabled = readOnly || (!checked && (!option.isEnabled || atLimit || !canManage))
              return (
                <DatasourceOptionCard
                  key={option.id}
                  option={option}
                  checked={checked}
                  disabled={disabled}
                  onToggle={(next) => onChange(toggleDatasource(selectedIds, option.id, next, TELEMETRY_DS_LIMIT))}
                />
              )
            })}
          </div>
        )}
        {atLimit && !readOnly && canManage && (
          <p className="text-xs text-muted-foreground" data-testid="agent-telemetry-ds-limit-note">
            {telemetryDsLimitNote(TELEMETRY_DS_LIMIT)}
          </p>
        )}
      </div>
    </SettingsCard>
  )
}
