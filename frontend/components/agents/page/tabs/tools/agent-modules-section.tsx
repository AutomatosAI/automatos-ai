'use client'

/**
 * PRD-297 §5.1 (US-101) — choose which active workspace modules this agent works with.
 *
 * Reads the workspace's modules via `useModules()` and offers only modules whose `state === 'on'`.
 * Changes flow into the shared settings draft (`modules`, saved under `configuration.modules` on Save).
 * Previously selected modules that have since been switched off remain visible only so they can be unchecked.
 * PRD-315 6.4: a card that opens and closes; closed, its line says how many are on and which.
 */
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { Checkbox } from '@/components/ui/checkbox'
import { useModulesCatalog } from '@/hooks/use-modules'
import type { ModuleRow } from '@/lib/modules/types'
import {
  MODULES_AUTO_NOTE,
  MODULES_EMPTY,
  MODULES_HINT,
  MODULES_LIMIT,
  MODULES_LOAD_ERROR,
  MODULES_LOADING,
  MODULES_OFF_BADGE,
  MODULES_TITLE,
  MODULES_UNAVAILABLE_BADGE,
  modulesLimitNote,
  onOfNamed,
} from './tools-copy'

export interface AgentModulesSectionProps {
  readonly selectedIds: readonly string[]
  readonly onChange: (next: string[]) => void
  readonly readOnly: boolean
  readonly isAuto?: boolean
  readonly opening: CardOpening
  /** The choice is not as it was last saved. */
  readonly unsaved?: boolean
}

function toggleModule(selected: readonly string[], id: string, checked: boolean, limit: number): string[] {
  if (checked) {
    if (selected.includes(id) || selected.length >= limit) return [...selected]
    return [...selected, id]
  }
  return selected.filter((item) => item !== id)
}

interface ModuleOption {
  readonly id: string
  readonly name: string
  readonly description: string
  readonly isOn: boolean
  readonly badge: string | null
}

function staleBadge(known: ModuleRow | undefined): string {
  return known?.state === 'off' ? MODULES_OFF_BADGE : MODULES_UNAVAILABLE_BADGE
}

function optionsFrom(rows: readonly ModuleRow[], selectedIds: readonly string[]): ModuleOption[] {
  const byId = new Map(rows.map((row) => [row.id, row]))
  const active: ModuleOption[] = rows
    .filter((row) => row.state === 'on')
    .map((row) => ({ id: row.id, name: row.name, description: row.description, isOn: true, badge: null }))
  const activeIds = new Set(active.map((opt) => opt.id))
  const stale: ModuleOption[] = selectedIds
    .filter((id) => !activeIds.has(id))
    .map((id) => {
      const known = byId.get(id)
      return {
        id,
        name: known?.name ?? id,
        description: known?.description ?? '',
        isOn: false,
        badge: staleBadge(known),
      }
    })
  return [...active, ...stale]
}

function usePickerModules() {
  const catalog = useModulesCatalog()
  const rows = catalog.data?.modules ?? []
  const limit = catalog.data?.agentMaxModules ?? MODULES_LIMIT
  return { rows, limit, isLoading: catalog.isLoading, isError: catalog.isError }
}

interface ModuleOptionCardProps {
  readonly option: ModuleOption
  readonly checked: boolean
  readonly disabled: boolean
  readonly onToggle: (checked: boolean) => void
}

function ModuleOptionCard({ option, checked, disabled, onToggle }: ModuleOptionCardProps) {
  return (
    <label
      data-testid={`agent-module-${option.id}`}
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
      <div className="min-w-0 flex-1 space-y-0.5">
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium text-foreground truncate">{option.name}</span>
          {option.badge && (
            <span className="text-xs rounded bg-muted px-1.5 py-0.5 text-muted-foreground">{option.badge}</span>
          )}
        </div>
        {option.description && <p className="text-xs text-muted-foreground line-clamp-2">{option.description}</p>}
      </div>
    </label>
  )
}

/** The closed card's line: Auto's rule, the list's state, or how many are on and which. */
function summaryOf(options: readonly ModuleOption[], selectedIds: readonly string[], isAuto: boolean, state: { isLoading: boolean; isError: boolean }): string {
  if (isAuto) return MODULES_AUTO_NOTE
  if (state.isLoading) return MODULES_LOADING
  if (state.isError) return MODULES_LOAD_ERROR
  if (options.length === 0) return MODULES_EMPTY
  return onOfNamed(options.filter((option) => selectedIds.includes(option.id)).map((option) => option.name), options.length)
}

export function AgentModulesSection({
  selectedIds,
  onChange,
  readOnly,
  isAuto = false,
  opening,
  unsaved = false,
}: AgentModulesSectionProps) {
  const { rows, limit, isLoading, isError } = usePickerModules()
  const options = optionsFrom(rows, selectedIds)
  const atLimit = selectedIds.length >= limit

  return (
    <SettingsCard
      title={MODULES_TITLE}
      description={<span className={`block ${READABLE_CLASS}`} data-testid="agent-modules-hint">{MODULES_HINT}</span>}
      summary={summaryOf(options, selectedIds, isAuto, { isLoading, isError })}
      unsaved={unsaved}
      testId="agent-modules-section"
      {...opening}
    >
      <div className="space-y-3">
        {isAuto && (
          <p className="text-sm text-muted-foreground" data-testid="agent-modules-auto-note">
            {MODULES_AUTO_NOTE}
          </p>
        )}
        {isLoading ? (
          <p className="text-sm text-muted-foreground">{MODULES_LOADING}</p>
        ) : isError ? (
          <p className="text-sm text-destructive">{MODULES_LOAD_ERROR}</p>
        ) : options.length === 0 ? (
          <p className="text-sm text-muted-foreground" data-testid="agent-modules-empty">
            {MODULES_EMPTY}
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {options.map((option) => {
              const checked = selectedIds.includes(option.id)
              const disabled = readOnly || (!checked && (!option.isOn || atLimit))
              return (
                <ModuleOptionCard
                  key={option.id}
                  option={option}
                  checked={checked}
                  disabled={disabled}
                  onToggle={(next) => onChange(toggleModule(selectedIds, option.id, next, limit))}
                />
              )
            })}
          </div>
        )}
        {atLimit && !readOnly && (
          <p className="text-xs text-muted-foreground" data-testid="agent-modules-limit-note">
            {modulesLimitNote(limit)}
          </p>
        )}
      </div>
    </SettingsCard>
  )
}
