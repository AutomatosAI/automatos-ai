'use client'

/**
 * PRD-293 §4.5, D25, D30, US-413 — the folded "Advanced" card the shell draws under the open section's body: every
 * row of the section the register marks advanced, folded shut until opened.
 *
 * - **Whose:** the read (`GET /api/system-settings/by-category`) answers the install's operator only, so only the
 *   operator gets the card; anyone else, and a person the read is refused to, gets none. Changing a row also needs
 *   the open workspace's manage permission (the bulk update's and the reset's gate): an operator who only reads the
 *   workspace sees the rows read-only, with who can change them.
 * - **When:** a section the register gives no Advanced row draws no card. The card reads nothing until it is first
 *   opened; it opens itself when the address's hash names one of its rows (a search result), so the row comes into
 *   view. A failed read shows the failed card with Retry, inside the card only.
 * - **Saving:** its own draft, Save bar and leave question (the section's body has its own): Save sends the edited
 *   rows only (./use-advanced.ts); Reset, and a secret's save or removal, happen at once.
 */
import { useMemo, useState } from 'react'
import type { ReactNode } from 'react'

import { sameSettingsSection } from '@/components/settings/parts/section-frame'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { DraftProvider, useDraft } from '@/components/shared/page/draft/draft-registry'
import { LeaveGuard } from '@/components/shared/page/draft/leave-guard'
import { SaveBar } from '@/components/shared/page/draft/save-bar'
import { LoadFailedCard } from '@/components/shared/page/load-states'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import type { SystemSetting } from '@/lib/api/system-settings'
import { settingsSection } from '@/lib/settings/sections'
import type { SettingsSectionId } from '@/lib/settings/sections'

import { advancedSettingsOf } from '../settings-register'
import { ADVANCED_LINE, ADVANCED_LOADING, ADVANCED_NAME, ADVANCED_TITLE, advancedSummary } from './advanced-copy'
import { AdvancedRow } from './advanced-row'
import { advancedRowsOf, changedCount, hashNamesAdvancedRow } from './advanced-rows'
import { ADVANCED_AREA, isRefused, rowActions, useAdvancedDraft, useAdvancedRead } from './use-advanced'

export const ADVANCED_CARD_TEST_ID = 'advanced-card'
export const ADVANCED_SAVE_BAR_TEST_ID = 'advanced-save-bar'
export const ADVANCED_LEAVE_DIALOG_TEST_ID = 'advanced-leave-dialog'

const AREAS = [ADVANCED_AREA]

interface RowsProps {
  readonly rows: readonly SystemSetting[]
  readonly canChange: boolean
  readonly reread: () => Promise<unknown>
}

function AdvancedRows({ rows, canChange, reread }: RowsProps) {
  const draft = useAdvancedDraft(rows, reread)
  const actions = useMemo(() => rowActions(reread), [reread])
  return (
    <>
      {rows.map((row) => (
        <AdvancedRow
          key={row.id} row={row} value={draft.valueOf(row)} onChange={(next) => draft.set(row, next)}
          readOnly={!canChange} actions={actions}
        />
      ))}
    </>
  )
}

interface CardProps {
  readonly section: SettingsSectionId
  readonly count: number
  readonly canChange: boolean
}

function AdvancedCardBody({ section, count, canChange }: CardProps) {
  const [open, setOpen] = useState(() => typeof window !== 'undefined' && hashNamesAdvancedRow(window.location.hash, section))
  const [asked, setAsked] = useState(open)
  const read = useAdvancedRead(asked)
  const draft = useDraft()
  const rows = read.data ? advancedRowsOf(read.data, section) : null
  if (isRefused(read.error)) return null
  const reread = read.refetch
  let body: ReactNode = <p role="status" className="m-0 py-4 text-[13px] text-muted-foreground">{ADVANCED_LOADING}</p>
  if (rows) body = <AdvancedRows rows={rows} canChange={canChange} reread={reread} />
  else if (read.isError && !read.isFetching) body = <div className="py-4"><LoadFailedCard name={ADVANCED_NAME} onRetry={() => { void reread() }} /></div>
  const changed = rows ? changedCount(rows) : null
  return (
    <SettingsCard
      title={ADVANCED_TITLE} description={ADVANCED_LINE} summary={advancedSummary(count, changed)}
      open={open} onOpenChange={(next) => { setOpen(next); if (next) setAsked(true) }}
      changed={Boolean(changed)} unsaved={draft.dirty} testId={ADVANCED_CARD_TEST_ID}
    >
      {asked ? body : null}
    </SettingsCard>
  )
}

function AdvancedFrame({ section, children, canChange }: { readonly section: SettingsSectionId; readonly children: ReactNode; readonly canChange: boolean }) {
  const samePage = useMemo(() => sameSettingsSection(section), [section])
  return (
    <DraftProvider areas={AREAS}>
      <LeaveGuard name={settingsSection(section).label} samePage={samePage} dialogTestId={ADVANCED_LEAVE_DIALOG_TEST_ID}>
        <div className="flex flex-col" data-testid="advanced-frame">
          {children}
          <SaveBar canEdit={canChange} testId={ADVANCED_SAVE_BAR_TEST_ID} className="mt-4 md:-mx-8 md:px-8" />
        </div>
      </LeaveGuard>
    </DraftProvider>
  )
}

export interface AdvancedCardProps {
  /** The open section. */
  readonly section: SettingsSectionId
  /** The install's operator (`useSystemRole().isAdmin`): the only person the read answers. */
  readonly isOperator: boolean
}

export function AdvancedCard({ section, isOperator }: AdvancedCardProps) {
  const manager = useIsWorkspaceManager()
  const count = advancedSettingsOf(section).length
  if (!isOperator || count === 0) return null
  return (
    <AdvancedFrame section={section} canChange={manager}>
      <AdvancedCardBody section={section} count={count} canChange={manager} />
    </AdvancedFrame>
  )
}
