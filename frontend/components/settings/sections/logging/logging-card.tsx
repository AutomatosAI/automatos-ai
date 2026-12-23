'use client'

/**
 * PRD-293 US-410, US-203 — the Logging card: the log level, saved with the section's Save, and the log format,
 * shown read-only with the value this process runs with and the reason. Each row draws where its value comes
 * from; the level offers Reset when it was set here, and is locked when the install's lock holds it.
 */
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SourceChip } from '@/components/settings/parts/source-chip'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import { isLocked, isResettable, sourceOf } from '../limits/install-rows'
import { RowResetDialog, useRowReset } from '../limits/reset-actions'
import { useRowEdits } from '../limits/use-row-edits'
import {
  DEFAULT_LOG_FORMAT, FORMAT_HELP, FORMAT_KEY, FORMAT_LABEL, FORMAT_REASON, LEVEL_APPLIES, LEVEL_HELP, LEVEL_KEY,
  LEVEL_LABEL, LEVEL_PLACEHOLDER, LOGGING_CARD_LINE, LOGGING_CARD_TITLE, LOGGING_CATEGORY, LOGGING_PART_LABEL,
  LOG_LEVELS, formatLabel,
} from './copy'

export const LOGGING_AREA_ID = 'logging'
const RULES = { [`${LOGGING_CATEGORY}.${LEVEL_KEY}`]: { kind: 'level' } } as const

export function loggingLabel(row: SystemSetting): string {
  return row.key === FORMAT_KEY ? FORMAT_LABEL : LEVEL_LABEL
}

export interface LoggingCardProps {
  readonly level: SystemSetting
  readonly format: SystemSetting
  readonly readOnly: boolean
  readonly onSave: (updates: readonly BulkUpdateRequest[]) => Promise<void>
  readonly onReset: (rows: readonly SystemSetting[]) => Promise<void>
}

export function LoggingCard({ level, format, readOnly, onSave, onReset }: LoggingCardProps) {
  const edits = useRowEdits([level], RULES)
  const reset = useRowReset(onReset)
  useDraftPart({
    id: LOGGING_AREA_ID, area: LOGGING_AREA_ID, label: LOGGING_PART_LABEL, dirty: edits.dirty,
    save: () => edits.saveWith(onSave),
    discard: edits.clear,
  })
  const levelText = edits.textOf(level)
  const picker = (ids: RowIds) => (
    <Select value={levelText} disabled={ids.disabled} onValueChange={(next) => edits.change(level, next)}>
      <SelectTrigger id={ids.controlId} className="h-9 w-40" aria-describedby={ids.helpId}>
        <SelectValue placeholder={LEVEL_PLACEHOLDER} />
      </SelectTrigger>
      <SelectContent>
        {LOG_LEVELS.map((option) => <SelectItem key={option} value={option}>{option}</SelectItem>)}
      </SelectContent>
    </Select>
  )
  return (
    <SettingsCard alwaysOpen title={LOGGING_CARD_TITLE} description={LOGGING_CARD_LINE} unsaved={edits.dirty} testId="logging-card">
      <SettingRow
        label={LEVEL_LABEL} help={`${LEVEL_HELP} ${LEVEL_APPLIES}`} keyName={`${LOGGING_CATEGORY}.${LEVEL_KEY}`}
        testId="log-level-row" id={settingAnchor(LOGGING_CATEGORY, LEVEL_KEY)} readOnly={readOnly} value={levelText} control={picker}
        lockedReason={isLocked(level) ? LOCKED_BY_ENVIRONMENT : undefined}
        marks={<SourceChip source={sourceOf(level)} label={LEVEL_LABEL} onReset={!readOnly && isResettable(level) ? () => reset.ask(level) : undefined} />}
      />
      <SettingRow
        label={FORMAT_LABEL} help={FORMAT_HELP} keyName={`${LOGGING_CATEGORY}.${FORMAT_KEY}`} testId="log-format-row"
        id={settingAnchor(LOGGING_CATEGORY, FORMAT_KEY)} readOnly value={formatLabel(format.value || DEFAULT_LOG_FORMAT)} lockedReason={FORMAT_REASON}
        marks={<SourceChip source={sourceOf(format)} label={FORMAT_LABEL} />}
      />
      <RowResetDialog reset={reset} labelOf={loggingLabel} />
    </SettingsCard>
  )
}
