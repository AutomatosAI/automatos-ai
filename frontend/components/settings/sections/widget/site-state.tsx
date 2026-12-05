/**
 * PRD-293 US-409 — a site's state as the server stores it, in words, with a dot in the tone that supports them.
 */
import { cn } from '@/lib/utils'
import type { SiteStatus } from '@/lib/sites/types'
import { STATUS_WORD } from './copy'

const DOT_TONE: Readonly<Record<SiteStatus, string>> = {
  active: 'bg-success',
  paused: 'bg-muted-foreground',
  disconnected: 'bg-warning',
  error: 'bg-destructive',
}

export function SiteState({ status }: { readonly status: SiteStatus }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-[12.5px] font-medium text-foreground" data-testid="site-state">
      <span aria-hidden="true" className={cn('h-[7px] w-[7px] rounded-full', DOT_TONE[status] ?? 'bg-muted-foreground')} />
      {STATUS_WORD[status] ?? status}
    </span>
  )
}
