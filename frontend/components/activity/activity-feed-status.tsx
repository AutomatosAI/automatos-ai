/**
 * How Classic's Activity list says a row's status: the words its filter offers, a mark and a tint
 * (activity-feed-row.tsx, activity-feed-group.tsx).
 */
import { Activity, AlertTriangle, CheckCircle, Clock } from 'lucide-react'

export const STATUS_OPTIONS = [
  { value: 'all', label: 'All Statuses' },
  { value: 'running', label: 'Working' },
  { value: 'completed', label: 'Done' },
  { value: 'failed', label: 'Needs Attention' },
  { value: 'pending', label: 'Upcoming' },
  { value: 'cancelled', label: 'Cancelled' },
  { value: 'paused', label: 'Partial' },
] as const

export function getStatusIcon(status: string) {
  switch (status) {
    case 'completed':
      return <CheckCircle className="w-5 h-5 text-success" />
    case 'failed':
      return <AlertTriangle className="w-5 h-5 text-destructive" />
    case 'running':
      return <Activity className="w-5 h-5 text-info animate-pulse" />
    default:
      return <Clock className="w-5 h-5 text-muted-foreground" />
  }
}

export function getStatusBg(status: string) {
  switch (status) {
    case 'completed':
      return 'bg-success/20'
    case 'failed':
      return 'bg-destructive/20'
    case 'running':
      return 'bg-info/20'
    default:
      return 'bg-secondary/50'
  }
}

/** PRD-292 §4.7: a status in the filter's own words (Done, Needs Attention, Working…), never "cooked" or "burnt". */
function statusWord(status: string): string {
  return STATUS_OPTIONS.find((opt) => opt.value === status)?.label ?? status
}

export function getStatusBadge(status: string) {
  const label = statusWord(status)
  switch (status) {
    case 'completed':
      return { label, className: 'bg-success/20 text-success border-success/30' }
    case 'failed':
      return { label, className: 'bg-destructive/20 text-destructive border-destructive/30' }
    case 'running':
      return { label, className: 'bg-info/20 text-info border-info/30' }
    default:
      return { label, className: 'bg-secondary/50 text-muted-foreground border-border/30' }
  }
}

/** The tint of a small pill: an agent that ran, a step. */
export function pillTint(status: string): string {
  switch (status) {
    case 'completed':
      return 'bg-success/10 text-success'
    case 'failed':
      return 'bg-destructive/10 text-destructive'
    case 'running':
      return 'bg-info/10 text-info'
    default:
      return 'bg-secondary/50 text-muted-foreground'
  }
}

/** The small mark beside a pill's name. */
export function PillIcon({ status }: { status: string }) {
  switch (status) {
    case 'completed':
      return <CheckCircle className="w-3 h-3" />
    case 'failed':
      return <AlertTriangle className="w-3 h-3" />
    case 'running':
      return <Activity className="w-3 h-3 animate-pulse" />
    default:
      return <Clock className="w-3 h-3" />
  }
}
