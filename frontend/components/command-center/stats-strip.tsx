'use client'

/**
 * StatsStrip — CD round-4 STATS-A: a six-cell editorial strip with
 * sparklines, mono numerals and semantic tones. The cells:
 *   WORKING · AGENTS · QUEUE · ATTENTION · CACHE-HIT · $ / REQ
 *
 * Live values come from `useActivityStats` for the workforce three and
 * `useNeedsYou()` for ATTENTION (PRD-252 R5: the one Needs-you number, which
 * has no period: F246), `useCostAnalyticsUnified` for CACHE-HIT (the share of
 * input tokens the providers served from prompt cache, PRD-231/#745) and
 * $/REQ, and `useHeartbeats()` for the scheduled count. Idle cells show their
 * zero state honestly ("idle", "0 high", "0 open", "no cached reads").
 *
 * PRD-292: each card opens the list behind its number (§4.8), says its window
 * when that is not the page's period (§4.9), and a failed read is a muted dash
 * (§4.7). The cards are built in stats-strip-cells.ts.
 */

import { useHeartbeats } from '@/hooks/use-heartbeats-api'
import { useActivityStats } from '@/hooks/use-activity-api'
import { useNeedsYou } from '@/hooks/use-needs-you'
import { useCostAnalyticsUnified } from '@/hooks/use-unified-analytics'
import { periodDays } from '@/lib/command-center/period'
import { analyticsHrefFor, isWorkspaceAdmin } from '@/lib/command-center/number-links'
import { useRole } from '@/lib/theme-sdk/context'

import { NumberStrip, STANDALONE_FRAME, type CardFrame } from './number-card'
import { costCells, workforceCells } from './stats-strip-cells'

export function StatsStrip({ frame = STANDALONE_FRAME }: { frame?: CardFrame }) {
  const stats = useActivityStats(frame.period)
  const needsYou = useNeedsYou()
  const heartbeats = useHeartbeats()
  const cost = useCostAnalyticsUnified(periodDays(frame.period))
  const { workspaceRole, systemRole } = useRole()
  const analyticsHref = analyticsHrefFor(isWorkspaceAdmin(workspaceRole, systemRole))

  const cells = [
    ...workforceCells({ stats, needsYou, heartbeats }),
    ...costCells(cost, analyticsHref),
  ]
  return <NumberStrip cells={cells} frame={frame} />
}
