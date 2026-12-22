'use client'

/**
 * PRD-291 §4.9a — the Heartbeat tab's main column is today's card, with its title and hint: the schedule,
 * where it reports and what it is asked (the editor's fields, or a viewer's read), or the loading and failed
 * states, drawn once. The tab lays it out with `TabColumns`, always in the same place, with Run now and the
 * last result as the side, or `side={null}` when there is neither (the card then keeps its place, mounted).
 */
import type { ReactNode } from 'react'
import { Activity } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { HEARTBEAT_HINT, HEARTBEAT_TITLE } from './heartbeat-copy'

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
