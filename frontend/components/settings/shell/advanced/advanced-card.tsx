'use client'

/**
 * PRD-293 §4.5, D25, D30, US-413 — the folded "Advanced" card the shell draws under the open section's body: every
 * row of the section the register marks advanced, folded shut until opened.
 *
 * - **Whose:** the read (`GET /api/system-settings/by-category`) answers the install's operator only, so only the
 *   operator gets the card; anyone else, and a person the read is refused to, gets none. Changing a row also needs
 *   the open workspace's manage permission (the bulk update's and the reset's gate): an operator who only reads the
 *   workspace sees the rows read-only, with who can change them.
 * - **When:** a section the register gives no Advanced row draws no card. The card comes back as it was left in this
 *   browser (PRD-315 1.10) and reads nothing until it is first opened; it opens itself whenever the address's hash names one of its rows (a search result, also one opened
 *   while the person is already on the section: ../use-address-hash.ts), and the section scrolls the row into view
 *   once it is drawn (../use-scroll-to-hash.ts). A failed read shows the failed card with Retry, inside the card only.
 * - **Saving:** its own draft and Save bar (the section's body has its own): Save sends the edited rows only
 *   (./use-advanced.ts); Reset, and a secret's save or removal, happen at once. Its leave guard hands the draft to
 *   the page's one leave question (the shell's `LeaveScope`), which covers the body's draft too; drawn alone, the
 *   card asks on its own.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'

import { sameSettingsSection } from '@/components/settings/parts/section-frame'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { useCardState } from '@/components/settings/parts/use-card-state'
import { DraftProvider, useDraft } from '@/components/shared/page/draft/draft-registry'
import { LeaveGuard } from '@/components/shared/page/draft/leave-guard'
import { SaveBar } from '@/components/shared/page/draft/save-bar'
import { LoadFailedCard } from '@/components/shared/page/load-states'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import type { SystemSetting } from '@/lib/api/system-settings'
import { settingsSection } from '@/lib/settings/sections'
import type { SettingsSectionId } from '@/lib/settings/sections'

import { advancedSettingsOf } from '../settings-register'
import { useAddressHash } from '../use-address-hash'
import { ADVANCED_LINE, ADVANCED_LOADING, ADVANCED_NAME, ADVANCED_TITLE, advancedSummary } from './advanced-copy'
import { AdvancedRow } from './advanced-row'
import { advancedRowsOf, changedCount, hashNamesAdvancedRow } from './advanced-rows'
import { ADVANCED_AREA, isRefused, rowActions, useAdvancedDraft, useAdvancedRead } from './use-advanced'

export const ADVANCED_CARD_TEST_ID = 'advanced-card'
export const ADVANCED_SAVE_BAR_TEST_ID = 'advanced-save-bar'
export const ADVANCED_LEAVE_DIALOG_TEST_ID = 'advanced-leave-dialog'

const AREAS = [ADVANCED_AREA]
const CARD_ID = 'advanced'
const CARD_IDS = [CARD_ID] as const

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

/** Opens the card for each new reading of the address's hash that names one of its rows. */
function useOpensOnHash(section: SettingsSectionId, open: () => void): void {
  const address = useAddressHash()
  const latest = useRef(open)
  latest.current = open
  useEffect(() => {
    if (address && hashNamesAdvancedRow(address.hash, section)) latest.current()
  }, [address, section])
}

function AdvancedCardBody({ section, count, canChange }: CardProps) {
  const { open, onOpenChange } = useCardState(CARD_IDS, 'closed', `settings.${section}.advanced`).bind(CARD_ID)
  const [asked, setAsked] = useState(open)
  if (open && !asked) setAsked(true)
  useOpensOnHash(section, () => onOpenChange(true))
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
      open={open} onOpenChange={onOpenChange}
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
