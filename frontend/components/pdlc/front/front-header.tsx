'use client'

import type { ReactNode } from 'react'
import Link from 'next/link'

import { PageHeader } from '@/components/shared'
import { PDLC_HREF } from '@/lib/pdlc/old-links'
import { cn } from '@/lib/utils'

/** The PDLC pages' larger head: the shared header, at the size this module's pages are drawn at. */
const HEADER_CLASS = [
  '[&_h1]:!m-0 [&_h1]:!text-[32px] [&_h1]:!leading-[1.15] [&_h1]:[text-wrap:balance] sm:[&_h1]:!text-[38px]',
  '[&_h1+p]:!mt-2 [&_h1+p]:!max-w-[62ch] [&_h1+p]:!text-[17px] [&_h1+p]:!text-muted-foreground',
  '[&_h1]:outline-none [&_.cc-actions]:!gap-2.5',
].join(' ')

export interface FrontHeaderProps {
  readonly title: string
  readonly lede?: ReactNode
  readonly actions?: ReactNode
  /** Draws "Back to Apps" above the head: every page but the front one. */
  readonly back?: boolean
  readonly className?: string
}

export function FrontHeader({ title, lede, actions, back = false, className }: FrontHeaderProps) {
  return (
    <div className="flex flex-col gap-6">
      {back && (
        <Link
          href={PDLC_HREF.apps}
          className="inline-flex min-h-[32px] items-center self-start text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground"
        >
          Back to Apps
        </Link>
      )}
      <PageHeader title={title} titleAccent="" lede={lede} actions={actions} className={cn(HEADER_CLASS, className)} />
    </div>
  )
}
