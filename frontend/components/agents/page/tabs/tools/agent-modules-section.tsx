'use client'

/**
 * PRD-297 §5.1 (US-101) — choose which active workspace modules this agent works with.
 *
 * Reads the workspace's modules via `useModules()` and offers only modules whose `state === 'on'`.
 * Changes flow into the shared settings draft (`modules`, saved under `configuration.modules` on Save).
 * Previously selected modules that have since been switched off remain visible only so they can be unchecked.
 */
import { Boxes } from 'lucide-react'

import { READABLE_CLASS } from '@/components/shared/page/columns'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { useModules } from '@/hooks/use-modules'
import type { ModuleRow } from '@/lib/modules/types'
import {
  MODULES_AUTO_NOTE,
  MODULES_EMPTY,
  MODULES_HINT,
  MODULES_LIMIT,
  MODULES_LIMIT_NOTE,
  MODULES_LOAD_ERROR,
  MODULES_LOADING,
  MODULES_OFF_BADGE,
  MODULES_TITLE,
} from './tools-copy'

export interface AgentModulesSectionProps {
  readonly selectedIds: readonly string[]
  readonly onChange: (next: string[]) => void
  readonly readOnly: boolean
  readonly isAuto?: boolean
}

function toggleModule(selected: readonly string[], id: string, checked: boolean): string[] {
  if (checked) {
    if (selected.includes(id) || selected.length >= MODULES_LIMIT) return [...selected]
    return [...selected, id]
  }
  return selected.filter((item) => item !== id)
}

interface ModuleOption {
  readonly id: string
  readonly name: string
  readonly description: string
  readonly isOn: boolean
}

function optionsFrom(rows: readonly ModuleRow[], selectedIds: readonly string[]): ModuleOption[] {
  const byId = new Map(rows.map((row) => [row.id, row]))
  const active: ModuleOption[] = rows
    .filter((row) => row.state === 'on')
    .map((row) => ({ id: row.id, name: row.name, description: row.description, isOn: true }))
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
      }
    })
  return [...active, ...stale]
}

export function AgentModulesSection({
  selectedIds,
  onChange,
  readOnly,
  isAuto = false,
}: AgentModulesSectionProps) {
  const modulesQuery = useModules()
  const options = optionsFrom(modulesQuery.data ?? [], selectedIds)
  const atLimit = selectedIds.length >= MODULES_LIMIT

  return (
    <Card className="bg-secondary/30 border-border/30" data-testid="agent-modules-section">
      <CardHeader>
        <CardTitle className="text-base flex items-center gap-2">
          <Boxes className="h-5 w-5 text-[hsl(var(--info))]" />
          {MODULES_TITLE}
        </CardTitle>
        <p className={`text-sm text-muted-foreground ${READABLE_CLASS}`} data-testid="agent-modules-hint">
          {MODULES_HINT}
        </p>
      </CardHeader>
      <CardContent className="space-y-3">
        {isAuto && (
          <p className="text-sm text-muted-foreground" data-testid="agent-modules-auto-note">
            {MODULES_AUTO_NOTE}
          </p>
        )}
        {modulesQuery.isLoading ? (
          <p className="text-sm text-muted-foreground">{MODULES_LOADING}</p>
        ) : modulesQuery.isError ? (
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
                <label
                  key={option.id}
                  data-testid={`agent-module-${option.id}`}
                  className={`flex items-start gap-3 rounded-lg border border-border/50 p-3 transition-colors ${
                    disabled ? 'opacity-60 cursor-not-allowed' : 'cursor-pointer hover:bg-secondary/50'
                  }`}
                >
                  <Checkbox
                    checked={checked}
                    disabled={disabled}
                    aria-label={option.name}
                    onCheckedChange={(value) => onChange(toggleModule(selectedIds, option.id, value === true))}
                    className="mt-0.5"
                  />
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium text-foreground truncate">{option.name}</span>
                      {!option.isOn && (
                        <span className="text-xs rounded bg-muted px-1.5 py-0.5 text-muted-foreground">
                          {MODULES_OFF_BADGE}
                        </span>
                      )}
                    </div>
                    {option.description && (
                      <p className="text-xs text-muted-foreground line-clamp-2">{option.description}</p>
                    )}
                  </div>
                </label>
              )
            })}
          </div>
        )}
        {atLimit && !readOnly && (
          <p className="text-xs text-muted-foreground" data-testid="agent-modules-limit-note">
            {MODULES_LIMIT_NOTE}
          </p>
        )}
      </CardContent>
    </Card>
  )
}
