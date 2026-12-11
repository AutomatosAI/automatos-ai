'use client'

/**
 * PRD-300 §5.10 (US-217) — "What changed": two versions from the compare route as it answers (the one shown now
 * beside the one shown before it, or beside the one that waits), named by their numbers and states ("Version 4,
 * waiting for approval, against version 3, shown now."), then the changes in words under Sources, Changed, Added and
 * Removed, each "Nothing." when empty. "Show the two versions" draws both; Close.
 */
import { useState } from 'react'
import { ChevronDown } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useDashboardCompare, useDashboardVersions, type CompareDashboardAgainst } from '@/hooks/use-dashboard-history'
import {
  CLOSE,
  COMPARE_LOADING,
  COMPARE_TITLE,
  GROUP_ADDED,
  GROUP_CHANGED,
  GROUP_REMOVED,
  GROUP_SOURCES,
  HIDE_TWO_VERSIONS,
  NOTHING_IN_GROUP,
  NOTHING_SHOWN_SIDE,
  SHOW_TWO_VERSIONS,
  VERSION_STATUS_WORDS,
  compareLede,
  sideWords,
} from '@/lib/dashboards/labels'
import type { ComparisonSide, VersionRow } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { cn } from '@/lib/utils'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'
import { OutlineChip } from '../page/chips'
import { changeGroups, type ChangeGroups } from './changes'
import { TwoVersions, type VersionSide } from './two-versions'
import { versionNumberOf } from './versions'

const NO_VERSIONS: readonly VersionRow[] = []

function sideOf(side: ComparisonSide, versions: readonly VersionRow[]): VersionSide {
  if (side.version === null || side.status === null) return { versionId: null, words: NOTHING_SHOWN_SIDE }
  return { versionId: side.version, words: sideWords(versionNumberOf(versions, side.version), VERSION_STATUS_WORDS[side.status]) }
}

function Groups({ groups }: { groups: ChangeGroups }) {
  const rows: readonly (readonly [string, readonly string[]])[] = [
    [GROUP_SOURCES, groups.sources],
    [GROUP_CHANGED, groups.changed],
    [GROUP_ADDED, groups.added],
    [GROUP_REMOVED, groups.removed],
  ]
  return (
    <ul className="m-0 list-none p-0" data-testid="what-changed">
      {rows.map(([group, sentences]) => (
        <li key={group} aria-label={group} className="flex items-start gap-2.5 border-b border-border py-2.5">
          <OutlineChip className="min-w-[74px] justify-center">{group}</OutlineChip>
          <div className="flex min-w-0 flex-col gap-1 text-[13.5px]">
            {(sentences.length === 0 ? [NOTHING_IN_GROUP] : sentences).map((sentence) => (
              <span key={sentence}>{sentence}</span>
            ))}
          </div>
        </li>
      ))}
    </ul>
  )
}

export interface CompareDialogProps {
  readonly dashboardId: string
  readonly against: CompareDashboardAgainst
  readonly onClose: () => void
}

export function CompareDialog({ dashboardId, against, onClose }: CompareDialogProps) {
  const comparison = useDashboardCompare(dashboardId, against)
  const versions = useDashboardVersions(dashboardId).data ?? NO_VERSIONS
  const [both, setBoth] = useState(false)
  const data = comparison.data
  const left = data === undefined ? null : sideOf(data.left, versions)
  const right = data === undefined ? null : sideOf(data.right, versions)
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className={cn('max-h-[85vh] overflow-y-auto', both ? 'sm:max-w-5xl' : 'sm:max-w-[560px]')} data-testid="compare-dialog">
        <DialogHeader>
          <DialogTitle className="font-serif text-[21px] font-medium">{COMPARE_TITLE}</DialogTitle>
          {left !== null && right !== null && <DialogDescription className="text-[13px]">{compareLede(right.words, left.words)}</DialogDescription>}
        </DialogHeader>
        {comparison.isLoading && <p className="text-[13px] text-muted-foreground">{COMPARE_LOADING}</p>}
        {comparison.isError && <p role="alert" className="text-[13px] text-foreground">{themeErrorMessage(comparison.error)}</p>}
        {data !== undefined && <Groups groups={changeGroups(data)} />}
        {both && left !== null && right !== null && <TwoVersions dashboardId={dashboardId} left={left} right={right} />}
        <DialogFooter className="gap-2 sm:justify-between">
          <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={data === undefined} onClick={() => setBoth((shown) => !shown)}>
            <ChevronDown aria-hidden className={BAR_ICON} />
            {both ? HIDE_TWO_VERSIONS : SHOW_TWO_VERSIONS}
          </Button>
          <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onClose}>
            {CLOSE}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
