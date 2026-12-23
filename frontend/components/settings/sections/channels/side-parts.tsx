'use client'

/**
 * PRD-293 US-209, US-407 — the pieces of Channels' side column: a fact (a label and its value), the last Test (a
 * dot and "Passed" or "Failed", where and when), and a link out to another section. Nothing here takes part in
 * a save.
 */
import type { ReactNode } from 'react'
import Link from 'next/link'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import type { ChannelLastTest } from '@/components/settings/channels/channel-types'
import { cn } from '@/lib/utils'

import { momentWords } from './channel-facts'
import { LAST_TEST_TITLE, TEST_FAILED, TEST_PASSED, lastTestLine } from './copy'

export const SIDE_LINE_CLASS = 'm-0 text-[13px] leading-normal text-muted-foreground'

export function Fact({ label, value }: { readonly label: string; readonly value: ReactNode }) {
  return (
    <div className="flex justify-between gap-3 text-[13px] leading-normal">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="m-0 break-words text-right font-medium text-foreground">{value}</dd>
    </div>
  )
}

export function FactList({ children }: { readonly children: ReactNode }) {
  return <dl className="m-0 flex flex-col gap-1.5">{children}</dl>
}

export interface LastTestCardProps {
  /** The last Test; null when none ran. */
  readonly test: ChannelLastTest | null
  /** The tested channel's platform, named on the list's card; left out on an opened channel. */
  readonly platform?: string
  /** What the card says when nothing was tested. */
  readonly none: string
}

export function LastTestCard({ test, platform, none }: LastTestCardProps) {
  const when = test ? momentWords(test.at) : null
  return (
    <SideCard title={LAST_TEST_TITLE} testId="channels-last-test">
      {test && when ? (
        <div className="flex flex-col gap-1.5">
          <span className="inline-flex items-center gap-1.5 text-[13.5px] font-medium text-foreground">
            <span aria-hidden="true" className={cn('h-[7px] w-[7px] rounded-full', test.ok ? 'bg-success' : 'bg-destructive')} />
            {test.ok ? TEST_PASSED : TEST_FAILED}
          </span>
          <p className={SIDE_LINE_CLASS}>{lastTestLine(test.ok, when, platform)}</p>
        </div>
      ) : (
        <p className={SIDE_LINE_CLASS}>{none}</p>
      )}
    </SideCard>
  )
}

export function SideLink({ href, children }: { readonly href: string; readonly children: ReactNode }) {
  return (
    <Link href={href} className={cn('w-fit rounded-sm text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)}>
      {children}
    </Link>
  )
}
