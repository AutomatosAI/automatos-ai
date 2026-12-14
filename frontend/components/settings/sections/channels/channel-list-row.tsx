'use client'

/**
 * PRD-293 US-407 — one row of the list shape: the platform's initial, its name (a link that opens it in place,
 * `?open=<id>`), one line under it, its state, and the actions a manager has. An editor or a viewer gets the
 * same row with no action.
 */
import type { ReactNode } from 'react'
import Link from 'next/link'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { settingsSectionHref } from '@/lib/settings/sections'
import { cn } from '@/lib/utils'

import { isOutboundOnlyPlatform, markOf } from './channel-platforms'
import { OPEN_PARAM } from './copy'

/** The address that opens a channel, or a platform to connect, in place. */
export function openChannelHref(id: string): string {
  return settingsSectionHref('channels', { params: { [OPEN_PARAM]: id } })
}

export interface ChannelListRowProps {
  readonly openId: string
  /** Canonical platform slug (e.g. 'discord'); falls back to ``openId`` on unconnected rows. */
  readonly platformId?: string
  readonly name: string
  readonly line?: string | null
  readonly state: ReactNode
  /** Absent for a reader. */
  readonly actions?: ReactNode
  readonly testId: string
}

export function ChannelListRow({ openId, platformId, name, line, state, actions, testId }: ChannelListRowProps) {
  return (
    <li className="flex min-h-[68px] flex-wrap items-center gap-3.5 py-3" data-testid={testId}>
      <span aria-hidden="true" className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-muted/60 text-sm font-semibold text-foreground">
        {markOf(name)}
      </span>
      <div className="flex min-w-[10rem] flex-1 flex-col gap-0.5">
        <div className="flex flex-wrap items-center gap-2">
          <Link href={openChannelHref(openId)} className={cn('w-fit rounded-sm text-sm font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)}>
            {name}
          </Link>
          {isOutboundOnlyPlatform(platformId ?? openId) && (
            <span
              data-testid="channel-outbound-only-badge"
              className="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground"
            >
              Outbound notifications only
            </span>
          )}
        </div>
        {line && <span className="break-words text-[12.5px] text-muted-foreground" data-testid="channel-line">{line}</span>}
      </div>
      {state}
      {actions}
    </li>
  )
}
