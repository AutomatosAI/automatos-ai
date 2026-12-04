'use client'

/**
 * PRD-292 §4.5 (US-201, D4, D15) — the Command Center's numbers, and the control that folds them. Open, both strips
 * show (the workforce strip and the "is it working?" strip). Folded, one line shows the four workforce numbers
 * (working, agents, queue, needs you), each still a link to its list (§4.8). Open by default; the choice is kept in
 * this browser for this workspace (use-numbers-fold.ts).
 *
 * §4.9: the cards follow the page's period where they can and name their own window where they do not; on a section
 * that draws no period select, every card names its window.
 */
import Link from 'next/link'
import { ChevronDown, ChevronUp } from 'lucide-react'

import { useActivityStats } from '@/hooks/use-activity-api'
import { useNeedsYou } from '@/hooks/use-needs-you'
import { periodShownOn, type CommandCenterPeriod } from '@/lib/command-center/period'

import { IsItWorkingStrip } from './is-it-working-strip'
import { toneColor, windowCaption, type CardFrame, type NumberCell } from './number-card'
import { StatsStrip } from './stats-strip'
import { workforceCells } from './stats-strip-cells'
import { useCommandCenterSection } from './use-command-center-address'
import { useNumbersFold } from './use-numbers-fold'

export const HIDE_NUMBERS = 'Hide the numbers'
export const SHOW_NUMBERS = 'Show the numbers'
/** The folded line's name for a screen reader. */
export const FOLDED_NUMBERS_LABEL = 'Workforce numbers'

/** The folded line does not show the scheduled count, so it does not read the schedule. */
const NO_SCHEDULE_READ = Object.freeze({})

const FOLDED_LINE_CLASS =
  'flex shrink-0 flex-wrap items-center gap-x-5 gap-y-1 rounded-[10px] border border-border bg-card px-4 py-1.5'
const FOLDED_LINK_CLASS =
  'inline-flex items-baseline gap-2 rounded-sm font-mono focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

function FoldButton({ folded, onPress }: { folded: boolean; onPress: () => void }) {
  const Icon = folded ? ChevronDown : ChevronUp
  return (
    <button type="button" className="cc-btn" aria-expanded={!folded} onClick={onPress}>
      <Icon style={{ width: 12, height: 12 }} aria-hidden="true" />
      {folded ? SHOW_NUMBERS : HIDE_NUMBERS}
    </button>
  )
}

function FoldedNumber({ cell }: { cell: NumberCell }) {
  const body = (
    <>
      <span className="text-[9.5px] font-semibold uppercase tracking-[0.1em] text-muted-foreground">{cell.label}</span>
      <span className="text-sm font-semibold tabular-nums" style={{ color: toneColor(cell.tone) }}>
        {cell.value}
      </span>
    </>
  )
  if (!cell.href) return <span className="inline-flex items-baseline gap-2 font-mono">{body}</span>
  return (
    <Link href={cell.href} className={FOLDED_LINK_CLASS}>
      {body}
    </Link>
  )
}

/** One line of the four workforce numbers, with the window they share when it is not the period on screen. */
function FoldedNumbers({ frame, onShow }: { frame: CardFrame; onShow: () => void }) {
  const stats = useActivityStats(frame.period)
  const needsYou = useNeedsYou()
  const cells = workforceCells({ stats, needsYou, heartbeats: NO_SCHEDULE_READ })
  const captions = new Set(cells.map((cell) => windowCaption(cell.window, frame)))
  const shared = captions.size === 1 ? Array.from(captions)[0] : null
  return (
    <div className={FOLDED_LINE_CLASS} role="group" aria-label={FOLDED_NUMBERS_LABEL}>
      {cells.map((cell) => (
        <FoldedNumber key={cell.label} cell={cell} />
      ))}
      {shared && <span className="font-mono text-[10.5px] text-muted-foreground">{shared}</span>}
      <span className="ml-auto">
        <FoldButton folded onPress={onShow} />
      </span>
    </div>
  )
}

export function CommandCenterNumbers({ period }: { period: CommandCenterPeriod }) {
  const { folded, setFolded } = useNumbersFold()
  const frame: CardFrame = { period, periodVisible: periodShownOn(useCommandCenterSection()) }
  if (folded) return <FoldedNumbers frame={frame} onShow={() => setFolded(false)} />
  return (
    <div className="flex shrink-0 flex-col gap-[inherit]">
      <div className="flex justify-end">
        <FoldButton folded={false} onPress={() => setFolded(true)} />
      </div>
      <StatsStrip frame={frame} />
      <IsItWorkingStrip frame={frame} />
    </div>
  )
}
