'use client'

/**
 * PRD-300 §5.10, §5.13 (US-217) — a dashboard's history, a manager's, in a sheet at the side: the versions, newest
 * first, each with its number, its state in words (shown now, waiting for approval, shown before, refused,
 * withdrawn), who saved it, when, its note and Compare (where the compare route can put it beside another). A version
 * the answer marks as one that can be shown again has "Show this version again", after its confirmation; no other
 * version has it. Only what the history's answer holds is shown.
 */
import { useState } from 'react'
import { GitCompare, RotateCcw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useDashboardVersions, type CompareDashboardAgainst } from '@/hooks/use-dashboard-history'
import { timeAt } from '@/lib/dashboards/format'
import {
  COMPARE,
  HISTORY,
  LOADING_HISTORY,
  NOTE_PREFIX,
  NO_VERSIONS,
  SHOW_VERSION_AGAIN,
  SOMEONE,
  SOURCE_SEPARATOR,
  VERSION_STATUS_WORDS,
  YOU,
  historyLede,
  versionNumber,
} from '@/lib/dashboards/labels'
import type { DashboardRecord, VersionRow, VersionStatus } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'
import { OutlineChip, WaitingChip } from '../page/chips'
import { RestoreDialog } from './restore-dialog'
import { compareFor } from './versions'

/** Each state's chip: a fill by meaning (the frame's), and its words always. */
const STATUS_FILL: Readonly<Record<VersionStatus, string>> = {
  shown: 'border-transparent bg-success text-success-foreground',
  waiting: '',
  replaced: '',
  refused: 'border-transparent bg-destructive text-destructive-foreground',
  withdrawn: '',
}

function StatusChip({ status }: { status: VersionStatus }) {
  const words = VERSION_STATUS_WORDS[status]
  if (status === 'waiting') return <WaitingChip className="self-auto">{words}</WaitingChip>
  return <OutlineChip className={STATUS_FILL[status]}>{words}</OutlineChip>
}

interface VersionItemProps {
  readonly row: VersionRow
  readonly number: number
  readonly compare: CompareDashboardAgainst | null
  readonly onCompare: (against: CompareDashboardAgainst) => void
  readonly onRestore: (row: VersionRow) => void
}

function VersionItem({ row, number, compare, onCompare, onRestore }: VersionItemProps) {
  const who = row.by_you ? YOU : row.saved_by_name ?? SOMEONE
  return (
    <li aria-label={versionNumber(number)} className="flex flex-col gap-1.5 rounded-lg border border-border p-3" data-testid="history-version">
      <div className="flex items-center gap-2">
        <b className="flex-1 text-[13.5px] font-semibold">{versionNumber(number)}</b>
        <StatusChip status={row.status} />
      </div>
      <p className="text-[12.5px]">
        {`${who}${SOURCE_SEPARATOR}`}
        <span className="font-mono text-[11.5px]">{timeAt(row.created_at, new Date())}</span>
      </p>
      {row.note !== null && row.note !== '' && <p className="text-[12.5px] text-muted-foreground">{`${NOTE_PREFIX}${row.note}`}</p>}
      {(compare !== null || row.can_restore) && (
        <div className="flex flex-wrap gap-2">
          {compare !== null && (
            <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={() => onCompare(compare)}>
              <GitCompare aria-hidden className={BAR_ICON} />
              {COMPARE}
            </Button>
          )}
          {row.can_restore && (
            <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={() => onRestore(row)}>
              <RotateCcw aria-hidden className={BAR_ICON} />
              {SHOW_VERSION_AGAIN}
            </Button>
          )}
        </div>
      )}
    </li>
  )
}

/** The version the history lists as shown: what a restore chosen from this list was made from. */
function shownIn(rows: readonly VersionRow[]): string | null {
  return rows.find((row) => row.status === 'shown')?.version ?? null
}

function Versions({ dashboardId, onCompare, onRestore }: { dashboardId: string; onCompare: VersionItemProps['onCompare']; onRestore: (choice: Restoring) => void }) {
  const versions = useDashboardVersions(dashboardId)
  if (versions.isLoading) return <p className="text-[13px] text-muted-foreground">{LOADING_HISTORY}</p>
  if (versions.isError) return <p role="alert" className="text-[13px] text-foreground">{themeErrorMessage(versions.error)}</p>
  const rows = versions.data ?? []
  if (rows.length === 0) return <p className="text-[13px] text-muted-foreground">{NO_VERSIONS}</p>
  return (
    <ol className="m-0 flex list-none flex-col gap-2.5 p-0" data-testid="history-versions">
      {rows.map((row, at) => (
        <VersionItem key={row.version} row={row} number={rows.length - at} compare={compareFor(row, rows)} onCompare={onCompare}
          onRestore={(version) => onRestore({ version, base: shownIn(rows) })} />
      ))}
    </ol>
  )
}

/** A version chosen to show again, and the version shown when it was chosen. */
interface Restoring {
  readonly version: VersionRow
  readonly base: string | null
}

export interface HistorySheetProps {
  readonly open: boolean
  readonly dashboard: DashboardRecord
  readonly needsApproval: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly onCompare: (against: CompareDashboardAgainst) => void
  /** A version was shown again (saved as a new version): `sentence` is the outcome to say. */
  readonly onRestored: (sentence: string) => void
}

export function HistorySheet({ open, dashboard, needsApproval, onOpenChange, onCompare, onRestored }: HistorySheetProps) {
  const [restoring, setRestoring] = useState<Restoring | null>(null)
  return (
    <>
      <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent side="right" className="flex w-full flex-col gap-3.5 overflow-y-auto sm:max-w-[440px]" aria-label={HISTORY}>
          <SheetTitle className="font-serif text-[21px] font-medium">{HISTORY}</SheetTitle>
          <SheetDescription className="text-[13px]">{historyLede(dashboard.title)}</SheetDescription>
          {open && <Versions dashboardId={dashboard.id} onCompare={onCompare} onRestore={setRestoring} />}
        </SheetContent>
      </Sheet>
      <RestoreDialog
        dashboardId={dashboard.id}
        version={restoring?.version ?? null}
        baseVersion={restoring?.base ?? null}
        needsApproval={needsApproval}
        onClose={() => setRestoring(null)}
        onRestored={(sentence) => {
          setRestoring(null)
          onRestored(sentence)
        }}
      />
    </>
  )
}
