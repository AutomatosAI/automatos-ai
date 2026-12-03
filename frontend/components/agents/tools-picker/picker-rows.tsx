'use client'

/**
 * PRD-286 Wave 3 — the rows of the agent Tools tab, in the look the agent screens have always drawn:
 * a tick box, the app's logo and name, a badge, and its description.
 */
import type { ReactNode } from 'react'

import { NO_DESCRIPTION } from '@/components/tools/app-view'
import { SIGN_IN_EXPIRED } from '@/components/tools/copy'
import { Badge } from '@/components/ui/badge'
import { Checkbox } from '@/components/ui/checkbox'
import { Label } from '@/components/ui/label'
import { ToolLogo } from '@/components/ui/tool-logo'
import { cn } from '@/lib/utils'
import type { PickerApp } from './agent-tool'
import { NOT_CONNECTED } from './picker-copy'

const ROW_CLASS = 'flex min-w-0 items-start space-x-3 p-3 bg-background/50 rounded-lg border border-border/50'

/**
 * PRD-291 US-405: nothing leaves the tile at any tile width. The name may shrink (`min-w-0`) and wraps inside the
 * room it has; the badge never shrinks; when the two cannot share a line the head wraps and the badge goes on the
 * line below the name.
 */
const HEAD_CLASS = 'flex min-w-0 flex-wrap items-center justify-between gap-x-2 gap-y-1'
const NAME_CLASS = 'flex min-w-0 items-center gap-2 font-medium'
const BADGE_FIT_CLASS = 'shrink-0 max-w-full'

function AppText({ app, badge }: { app: PickerApp; badge: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col space-y-1">
      <div className={HEAD_CLASS} data-testid="picker-app-head">
        <span className={NAME_CLASS} data-testid="picker-app-name">
          <span className="flex shrink-0 items-center justify-center">
            <ToolLogo name={app.displayName} logo={app.logo} size={20} showBackground={false} />
          </span>
          <span className="min-w-0 break-words leading-snug">{app.displayName}</span>
        </span>
        {badge}
      </div>
      <p className="text-xs text-muted-foreground line-clamp-2">{app.description || NO_DESCRIPTION}</p>
    </div>
  )
}

interface AppTickRowProps {
  readonly app: PickerApp
  /** The tick box's id: unique on the page. */
  readonly inputId: string
  readonly checked: boolean
  readonly onToggle: (app: PickerApp) => void
  /** This agent's app that the workspace has not connected: marked so, with its Connect. */
  readonly notConnected?: boolean
  /** PRD-286 W5: and its sign-in expired: marked "Sign-in expired" (its Connect reads Reconnect). */
  readonly expired?: boolean
  readonly connect?: ReactNode
  /** The viewer's read: the tick box shows the state and cannot change it. */
  readonly disabled?: boolean
}

function RowBadge({ app, notConnected, expired }: { app: PickerApp; notConnected: boolean; expired: boolean }) {
  if (!notConnected) {
    return <Badge variant="outline" className={`text-xs scale-90 ${BADGE_FIT_CLASS}`} data-testid="picker-app-badge">{app.provider}</Badge>
  }
  return (
    <Badge variant="outline" className={`text-xs scale-90 border-warning/40 text-warning ${BADGE_FIT_CLASS}`} data-testid="picker-app-badge">
      {expired ? SIGN_IN_EXPIRED : NOT_CONNECTED}
    </Badge>
  )
}

export function AppTickRow({ app, inputId, checked, onToggle, notConnected = false, expired = false, connect, disabled = false }: AppTickRowProps) {
  const badge = <RowBadge app={app} notConnected={notConnected} expired={expired} />
  return (
    <div
      className={ROW_CLASS}
      data-testid="picker-app"
      data-app={app.name}
      data-connected={notConnected ? 'false' : 'true'}
      data-expired={notConnected && expired ? 'true' : undefined}
    >
      <Checkbox id={inputId} checked={checked} onCheckedChange={() => onToggle(app)} disabled={disabled} className="mt-1" aria-label={app.displayName} />
      <div className="flex-1 min-w-0 space-y-2">
        <Label htmlFor={inputId} className={cn('block min-w-0', !disabled && 'cursor-pointer')}>
          <AppText app={app} badge={badge} />
        </Label>
        {connect}
      </div>
    </div>
  )
}

/** A search match: an app the workspace has not connected, with its Connect. */
export function MatchRow({ app, connect }: { app: PickerApp; connect: ReactNode }) {
  return (
    <div className={ROW_CLASS} data-testid="picker-match" data-app={app.name}>
      <div className="flex-1 min-w-0 space-y-2">
        <AppText app={app} badge={null} />
        {connect}
      </div>
    </div>
  )
}
