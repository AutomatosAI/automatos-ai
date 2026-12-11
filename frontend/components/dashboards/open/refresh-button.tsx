'use client'

/**
 * PRD-300 §5.10 (US-212) — the bar's Refresh, in its three looks: at rest ("Refresh"); while the answer is out
 * ("Refreshing", with a spinner, not pressable); and after it, not pressable until the server allows it again
 * ("Refreshed just now" after an answer, "Refresh" after a refusal). While it cannot be pressed it is described by
 * the line under the bar that says when it can (`againId`).
 */
import { Check, Loader2, RefreshCw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { REFRESH, REFRESHED_JUST_NOW, REFRESHING } from '@/lib/dashboards/labels'
import { cn } from '@/lib/utils'

import { BAR_BUTTON, BAR_ICON } from './bar-button'
import type { RefreshControl } from './use-refresh-control'

export function RefreshButton({ control, againId }: { control: RefreshControl; againId: string }) {
  if (control.asking) {
    return (
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled aria-disabled="true">
        <Loader2 aria-hidden className={cn(BAR_ICON, 'animate-spin')} />
        {REFRESHING}
      </Button>
    )
  }
  const describedBy = control.locked ? againId : undefined
  return (
    <Button
      type="button"
      size="sm"
      variant="outline"
      className={BAR_BUTTON}
      disabled={control.locked}
      aria-describedby={describedBy}
      onClick={control.ask}
    >
      {control.locked && control.done ? <Check aria-hidden className={BAR_ICON} /> : <RefreshCw aria-hidden className={BAR_ICON} />}
      {control.locked && control.done ? REFRESHED_JUST_NOW : REFRESH}
    </Button>
  )
}
