'use client'

/**
 * PRD-315 4.3 — what waits for a sign-in, as one row for each kind: the apps whose sign-in expired ("2 apps need you
 * to sign in again") and the apps agents need that are not connected. A row names its first apps, each with Reconnect
 * or Connect beside it, then Show more. An app's name opens its details popup, as its card did. Nothing is drawn when
 * nothing waits. Such an app is not listed again under Your apps or All apps.
 *
 * PRD-286 W5: both kinds come from `needs_connecting` of `GET /api/tools/connected`, in the server's order.
 */
import { KeyRound, Plug } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import { ToolLogo } from '@/components/ui/tool-logo'
import { cn } from '@/lib/utils'
import type { AppView } from './app-view'
import { ConnectControl } from './connect-control'
import {
  ASK_TO_CONNECT, NEEDS_CONNECTING_TITLE, SIGN_IN_EXPIRED, expiredNote, neededBy, neededTitle, signInAgainTitle, usedBy,
} from './copy'
import type { ConnectPermission } from './use-tools-connect'

/** The apps a row names before Show more: one line of them on a wide screen. */
export const ROW_FIRST_APPS = 4
const LOGO_SIZE = 28

export interface ConnectProps {
  readonly permission: ConnectPermission
  readonly connecting: string | null
  readonly onConnect: (app: AppView) => void
}

interface NeedsConnectingProps extends ConnectProps {
  readonly apps: readonly AppView[]
  readonly onOpen: (app: AppView) => void
}

/** The small line under the name, and the whole of it for its tooltip: who uses the app, or who needs it. */
function notesOf(app: AppView): { readonly line: string; readonly whole: string } {
  const names = app.agents.map((agent) => agent.name)
  if (!app.expired) return { line: neededBy(names), whole: neededBy(names) }
  return { line: names.length > 0 ? usedBy(names) : SIGN_IN_EXPIRED, whole: expiredNote(names) }
}

function WaitingApp({ app, onOpen, permission, connecting, onConnect }: Omit<NeedsConnectingProps, 'apps'> & { readonly app: AppView }) {
  const { line, whole } = notesOf(app)
  return (
    <li
      data-testid="needs-connecting-app"
      data-app={app.name}
      data-expired={app.expired === true ? 'true' : undefined}
      className="flex min-w-0 items-center gap-2 rounded-lg border border-border bg-card px-2 py-1.5"
    >
      <button
        type="button"
        title={whole || undefined}
        onClick={() => onOpen(app)}
        className={cn('flex min-w-0 flex-1 items-center gap-2 rounded-md bg-transparent p-0 text-left', FOCUS_RING, TOUCH_TARGET)}
      >
        <span className="flex shrink-0" aria-hidden="true">
          <ToolLogo logo={app.logo} name={app.displayName} size={LOGO_SIZE} />
        </span>
        <span className="min-w-0">
          <span className="block truncate text-[13px] font-medium text-foreground">{app.displayName}</span>
          <span className="block truncate text-[11.5px] text-muted-foreground">{line}</span>
        </span>
      </button>
      {permission !== 'no' && (
        <ConnectControl
          label={app.displayName}
          permission={permission}
          connecting={connecting === app.name}
          busy={connecting !== null}
          onConnect={() => onConnect(app)}
          className={cn('h-8 shrink-0 px-2 text-xs', TOUCH_TARGET)}
          reconnect={app.expired === true}
        />
      )}
    </li>
  )
}

interface WaitingRowProps extends NeedsConnectingProps {
  readonly title: string
  readonly expired: boolean
}

function WaitingRow({ title, expired, apps, ...entry }: WaitingRowProps) {
  const rows = useFirstRows(apps, ROW_FIRST_APPS)
  const Icon = expired ? KeyRound : Plug
  return (
    <div
      data-testid={expired ? 'sign-in-again' : 'agents-need'}
      className={cn('space-y-2 rounded-lg border px-4 py-3', expired ? 'border-warning/60 bg-warning/10' : 'border-border bg-card')}
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <h3 className="m-0 flex items-center gap-2 text-sm font-semibold text-foreground">
          <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
          {title}
        </h3>
        {entry.permission === 'no' && (
          <span data-testid="ask-to-connect" className="text-xs text-muted-foreground">{ASK_TO_CONNECT}</span>
        )}
        <div className="sm:ml-auto">
          <ShowMore list={rows} testId="needs-connecting-more" />
        </div>
      </div>
      <ul className="m-0 grid list-none grid-cols-1 gap-2 p-0 sm:grid-cols-2 xl:grid-cols-4">
        {rows.shown.map((app) => (
          <WaitingApp key={app.name} app={app} {...entry} />
        ))}
      </ul>
    </div>
  )
}

export function NeedsConnectingSection({ apps, ...row }: NeedsConnectingProps) {
  if (apps.length === 0) return null
  const expired = apps.filter((app) => app.expired === true)
  const needed = apps.filter((app) => app.expired !== true)
  return (
    <section aria-label={NEEDS_CONNECTING_TITLE} className="space-y-3" data-testid="needs-connecting">
      {expired.length > 0 && (
        <WaitingRow title={signInAgainTitle(expired.length, row.permission !== 'no')} expired apps={expired} {...row} />
      )}
      {needed.length > 0 && <WaitingRow title={neededTitle(needed.length)} expired={false} apps={needed} {...row} />}
    </section>
  )
}
