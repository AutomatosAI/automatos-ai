/** PRD-315 1.4, 1.5 — how a line of Settings → Models' side column, and a link in it, are set. */
import { FOCUS_RING } from '@/components/settings/parts/chips'
import { cn } from '@/lib/utils'

export const SIDE_LINE_CLASS = 'm-0 text-[13px] leading-normal text-muted-foreground'
export const SIDE_LINK_CLASS = cn('rounded-sm font-medium text-primary underline-offset-2 hover:underline', FOCUS_RING)
