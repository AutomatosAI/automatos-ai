'use client'

/**
 * PRD-291 §4.9a — how the Heartbeat tab is laid out from its own width. The main column is today's card,
 * with its title and hint: the schedule, where it reports and what it is asked (the editor's fields, or a
 * viewer's read). The side column holds Run now and the last result, as plain bordered sections, as the
 * General tab's side does. With nothing for the side (no last result and no Run now), none is drawn and the
 * card keeps to a readable width; loading and a failed read are drawn once, in the card.
 */
import { useCallback, useEffect, useRef, type ReactNode } from 'react'
import { Activity } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { READABLE_CLASS, TabColumns } from '../../tab-layout'
import { HEARTBEAT_HINT, HEARTBEAT_TITLE } from './heartbeat-copy'

/** The Enable switch's id, so focus can be put back on it (`useKeepEnableFocus`). */
export const ENABLE_SWITCH_ID = 'heartbeat-enable'

/** The main column's card: the tab's title and hint, then what it is given. */
export function HeartbeatCard({ children }: { children: ReactNode }) {
  return (
    <Card className="bg-secondary/30 border-border/30">
      <CardHeader>
        <CardTitle className="text-base flex items-center gap-2">
          <Activity className="h-5 w-5 text-[hsl(var(--info))]" />
          {HEARTBEAT_TITLE}
        </CardTitle>
        <p className={`text-sm text-muted-foreground ${READABLE_CLASS}`}>{HEARTBEAT_HINT}</p>
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  )
}

export interface HeartbeatColumnsProps {
  /** The card, with its content. */
  readonly main: ReactNode
  /** Run now and the last result; null when there is neither, and then no side is drawn. */
  readonly side: ReactNode | null
}

export function HeartbeatColumns({ main, side }: HeartbeatColumnsProps) {
  if (side === null) return <div className={READABLE_CLASS} data-testid="heartbeat-main-only">{main}</div>
  return <TabColumns main={main} side={side} />
}

/**
 * Turning the heartbeat on or off can add or remove the side column (Run now is drawn only while it is
 * on), which draws the card again. Call the returned function when the Enable switch changes: once the
 * tab has been drawn with the new value, focus is put back on the switch, so a keyboard user keeps their place.
 */
export function useKeepEnableFocus(enabled: boolean): () => void {
  const changed = useRef(false)
  useEffect(() => {
    if (!changed.current) return
    changed.current = false
    const target = document.getElementById(ENABLE_SWITCH_ID)
    if (target && document.activeElement !== target) target.focus()
  }, [enabled])
  return useCallback(() => { changed.current = true }, [])
}
