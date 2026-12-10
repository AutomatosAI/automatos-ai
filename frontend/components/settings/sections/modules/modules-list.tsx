'use client'

/**
 * PRD-293 US-406 — the list of every module this install knows, in the list shape: one card per kind of state
 * (in this workspace, ready to switch on, not available here yet), each module a row. An install with no
 * module shows one card that says so. A failed read never reaches here: the section frame shows the failed card.
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { NO_MODULES, NO_MODULES_HINT } from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { EMPTY_TITLE } from './copy'
import { ModuleListRow } from './module-list-row'
import { groupsOf } from './module-groups'

const LIST_CLASS = 'm-0 flex list-none flex-col divide-y divide-border/60 p-0'

export interface ModulesListProps {
  readonly rows: readonly ModuleRow[]
  readonly readOnly: boolean
  readonly onKeyMinted: (secret: string, rotated?: boolean) => void
}

function EmptyCard() {
  return (
    <SettingsCard alwaysOpen title={EMPTY_TITLE} testId="modules-empty">
      <div className="flex flex-col gap-1 py-4">
        <p className="m-0 text-sm font-medium text-foreground">{NO_MODULES}</p>
        <p className="m-0 text-[13px] leading-normal text-muted-foreground">{NO_MODULES_HINT}</p>
      </div>
    </SettingsCard>
  )
}

export function ModulesList({ rows, readOnly, onKeyMinted }: ModulesListProps) {
  if (rows.length === 0) return <EmptyCard />
  return (
    <>
      {groupsOf(rows).map(({ words, rows: inGroup }) => (
        <SettingsCard key={words.id} alwaysOpen title={words.title} description={words.description} testId={`modules-${words.id}`}>
          <ul className={LIST_CLASS} aria-label={words.title}>
            {inGroup.map((row) => (
              <ModuleListRow key={row.id} row={row} readOnly={readOnly} onKeyMinted={onKeyMinted} />
            ))}
          </ul>
        </SettingsCard>
      ))}
    </>
  )
}
