'use client'

/**
 * PRD-315 D6 — the ways in to the two review queues, on Workspace Admin: pages no menu names. Each is there for the
 * person who may open it: an operator of the install, in an edition that has the page.
 */
import Link from 'next/link'
import { ArrowRight } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { useSystemRoleOptional } from '@/contexts/role-context'
import { REVIEW_QUEUES } from '@/lib/admin/review-queues'
import { isRouteAvailableInEdition } from '@/lib/auth-edition'
import { cn } from '@/lib/utils'

const NAV_LABEL = 'Review queues'

const LINK_CLASS = cn(
  'flex items-center gap-3 rounded-lg border border-border bg-card px-4 py-2.5 no-underline hover:bg-secondary/50',
  TOUCH_TARGET,
  FOCUS_RING,
)

export function ReviewQueueLinks() {
  const isOperator = useSystemRoleOptional()?.isAdmin === true
  const queues = isOperator ? REVIEW_QUEUES.filter((queue) => isRouteAvailableInEdition(queue.href)) : []
  if (queues.length === 0) return null
  return (
    <nav aria-label={NAV_LABEL} className="grid gap-3 sm:grid-cols-2">
      {queues.map((queue) => (
        <Link key={queue.href} href={queue.href} className={LINK_CLASS}>
          <span className="flex min-w-0 flex-1 flex-col">
            <span className="text-sm font-medium text-foreground">{queue.label}</span>
            <span className="text-xs text-muted-foreground">{queue.line}</span>
          </span>
          <ArrowRight className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
        </Link>
      ))}
    </nav>
  )
}
