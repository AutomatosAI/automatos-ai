'use client'

/**
 * PRD-300 §5.8, §5.14 (US-210) — a tile's state line, when its source is not plainly working: one or two sentences
 * in Automatos's own words with the state's icon (never colour alone), and at most one action. A manager gets the
 * action the state names: Refresh, Open Tools, or Connect <app> (both go to the app's own Tools page); anyone else
 * reads the words only. The icon takes its token by meaning: `info` for part of the answer, the warning ink for out
 * of date, `destructive` for failed, the quiet text colour for the rest.
 */
import Link from 'next/link'
import { AlertCircle, Clock, Info, Lock, PauseCircle, Plug, RefreshCw, Wrench, type LucideIcon } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { withAsk } from '@/lib/dashboards/labels'
import type { TileAction, TileState, TileStateKind } from '@/lib/dashboards/tile-state'
import { TOOLS_PATH, toolsAppPath } from '@/lib/tools/links'
import { cn } from '@/lib/utils'

/**
 * The colour of warning words and icons on a surface: the theme's warning ink, or the text colour where a theme
 * sets none (`warning` itself cannot be text on a tile). The one arbitrary colour class of the dashboard tiles.
 */
export const WARN_INK = 'text-[hsl(var(--warn-ink,var(--foreground)))]'

interface StateLook {
  readonly icon: LucideIcon
  readonly tone: string
}

const QUIET = 'text-muted-foreground'

const LOOKS: Readonly<Record<Exclude<TileStateKind, 'working'>, StateLook>> = {
  waiting: { icon: Clock, tone: QUIET },
  nothing: { icon: Info, tone: QUIET },
  partial: { icon: Info, tone: 'text-info' },
  stale: { icon: Clock, tone: WARN_INK },
  failed: { icon: AlertCircle, tone: 'text-destructive' },
  not_connected: { icon: Plug, tone: QUIET },
  unavailable: { icon: PauseCircle, tone: QUIET },
  not_yours: { icon: Lock, tone: QUIET },
}

const ACTION = 'h-7 gap-1.5 rounded-md px-2.5 text-xs'
const ACTION_ICON = 'h-3.5 w-3.5'

interface ActionProps {
  readonly action: TileAction
  /** The app a tool feed reads, as the page declares it, for the Tools page link. */
  readonly app: string | undefined
  readonly onRefresh: (() => void) | undefined
}

function StateAction({ action, app, onRefresh }: ActionProps) {
  if (action.kind === 'refresh') {
    return (
      <Button type="button" variant="outline" size="sm" className={ACTION} disabled={onRefresh === undefined} onClick={onRefresh}>
        <RefreshCw aria-hidden className={ACTION_ICON} />
        {action.label}
      </Button>
    )
  }
  const connect = action.kind === 'connect'
  const Icon = connect ? Plug : Wrench
  return (
    <Button asChild variant={connect ? 'default' : 'outline'} size="sm" className={ACTION}>
      <Link href={connect ? toolsAppPath(app ?? action.app) : TOOLS_PATH}>
        <Icon aria-hidden className={ACTION_ICON} />
        {action.label}
      </Link>
    </Button>
  )
}

/** The words of the line: anyone who is not a manager also reads who can act. */
export function stateWords(state: TileState): string {
  const line = state.line ?? ''
  return state.askWords === null ? line : withAsk(line, state.askWords)
}

export function TileStateLine({ state, app, onRefresh }: { state: TileState } & Omit<ActionProps, 'action'>) {
  if (state.kind === 'working' || state.line === null) return null
  const look = LOOKS[state.kind]
  const Icon = look.icon
  return (
    <div role="status" className="flex items-start gap-2 rounded-md bg-secondary px-2.5 py-2 text-[12.5px] leading-[1.4] text-foreground">
      <Icon aria-hidden className={cn('mt-px h-3.5 w-3.5 flex-none', look.tone)} />
      <div className="min-w-0 flex-1">
        {stateWords(state)}
        {state.action && (
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            <StateAction action={state.action} app={app} onRefresh={onRefresh} />
          </div>
        )}
      </div>
    </div>
  )
}
