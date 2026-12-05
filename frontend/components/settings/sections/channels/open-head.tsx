'use client'

/**
 * PRD-293 US-407 — the head of a channel, or a platform to connect, opened in place: a link back to the list,
 * the name and one line, then its state and the actions a manager has.
 */
import type { ReactNode } from 'react'
import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { settingsSectionHref } from '@/lib/settings/sections'
import { cn } from '@/lib/utils'

import { BACK_TO_LIST } from './copy'

export interface OpenHeadProps {
  readonly name: string
  readonly line: string
  readonly state: ReactNode
  readonly actions?: ReactNode
}

export function OpenHead({ name, line, state, actions }: OpenHeadProps) {
  return (
    <header className="flex flex-col gap-3.5" data-testid="channel-open-head">
      <Link href={settingsSectionHref('channels')} className={cn('inline-flex w-fit items-center gap-1.5 rounded-sm text-[13px] font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)}>
        <ArrowLeft className="h-[15px] w-[15px]" aria-hidden="true" />
        {BACK_TO_LIST}
      </Link>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <h2 className="m-0 font-serif text-[22px] font-medium leading-tight text-foreground">{name}</h2>
          <p className="m-0 max-w-[68ch] text-sm leading-normal text-muted-foreground">{line}</p>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {state}
          {actions}
        </div>
      </div>
    </header>
  )
}
