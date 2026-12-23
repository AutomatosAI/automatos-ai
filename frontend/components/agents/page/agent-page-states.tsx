'use client'

/**
 * PRD-291 §4.7 (US-109) — the open agent's other states.
 * - Loading holds the shape of the head and the tab row (the list holds its own, beside it); its body is the tab
 *   body's box (TAB_BODY_CLASS), so the page does not move when the agent arrives, and its rows keep to the
 *   readable measure.
 * - An agent that no longer exists, or an address whose id is not an agent's number, says so, with a link
 *   to the Roster.
 * - A failed load says that nothing was changed, with Retry.
 */
import type { ReactNode } from 'react'
import Link from 'next/link'

import { READABLE_CLASS, TAB_BODY_CLASS } from '@/components/shared/page/columns'
import { RETRY } from '@/components/shared/page/page-copy'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { ROSTER_HREF } from '@/lib/agents/agent-address'
import {
  FAILED_BODY, FAILED_TITLE, GO_TO_ROSTER, LOADING_AGENT, NOT_FOUND_BODY, NOT_FOUND_TITLE,
} from './agent-page-copy'

const SKELETON_FIELD_OPACITIES = [1, 0.7, 0.45] as const

export function AgentPageLoading() {
  return (
    <div aria-busy="true" data-testid="agent-page-loading" className="flex flex-col">
      <div className="flex gap-4 px-4 pb-4 pt-6 md:px-10">
        <Skeleton className="h-[52px] w-[52px] rounded-xl" />
        <div className="flex flex-1 flex-col gap-2">
          <Skeleton className="h-6 w-1/2 rounded-md" />
          <Skeleton className="h-3 w-1/3 rounded-md" />
          <Skeleton className="h-3 w-1/4 rounded-md" />
        </div>
      </div>
      <Skeleton className="mx-4 h-11 rounded-none md:mx-10" />
      <div className={`${TAB_BODY_CLASS} flex flex-col gap-4`}>
        {SKELETON_FIELD_OPACITIES.map((opacity) => (
          <Skeleton key={opacity} className={`h-10 rounded-lg ${READABLE_CLASS}`} style={{ opacity }} />
        ))}
        <span role="status" className="text-xs text-muted-foreground">{LOADING_AGENT}</span>
      </div>
    </div>
  )
}

function Message({ title, body, children, testId }: { title: string; body: string; children: ReactNode; testId: string }) {
  return (
    <div data-testid={testId} className="flex flex-1 flex-col items-center justify-center gap-3 px-6 py-24 text-center">
      <h2 className="font-serif text-2xl font-medium text-foreground">{title}</h2>
      <p className="max-w-[380px] text-sm text-muted-foreground">{body}</p>
      <div className="mt-2 flex gap-2">{children}</div>
    </div>
  )
}

export function AgentNotFound() {
  return (
    <Message title={NOT_FOUND_TITLE} body={NOT_FOUND_BODY} testId="agent-not-found">
      <Button asChild><Link href={ROSTER_HREF}>{GO_TO_ROSTER}</Link></Button>
    </Message>
  )
}

export function AgentLoadFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <Message title={FAILED_TITLE} body={FAILED_BODY} testId="agent-load-failed">
      <Button type="button" onClick={onRetry}>{RETRY}</Button>
    </Message>
  )
}
