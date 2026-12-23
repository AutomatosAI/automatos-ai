'use client'

/**
 * PRD-307 §4.3 — where an opened prompt is drawn, for the parts that differ by it. With no provider it is a stored
 * prompt in Settings → Prompts: a test run is opened by its address, and the install pays for a test. In the
 * "Versions and tests" dialog of a workspace's own prompt (`components/prompts`) there is no address: a run is opened
 * in place, the workspace pays, and the page behind is told when other words went live.
 */
import { createContext, useContext, type ReactNode } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { cn } from '@/lib/utils'

import { promptsHref } from './prompt-model'

export interface PromptPlace {
  /** Shows a test run's result in place of the text; null: the text again. */
  readonly openRun: (runId: string | null) => void
  /** Other words went live: Make live or Roll back. */
  readonly onLive: (words: string) => void
}

const PlaceContext = createContext<PromptPlace | null>(null)

export const PromptPlaceProvider = PlaceContext.Provider

/** The dialog the prompt is opened in; null in Settings → Prompts. */
export function usePromptPlace(): PromptPlace | null {
  return useContext(PlaceContext)
}

/** Opens a test run's result where the prompt is opened. */
export function useOpenRun(slug: string): (runId: string) => void {
  const place = usePromptPlace()
  const router = useRouter()
  return (runId) => (place ? place.openRun(runId) : router.replace(promptsHref(slug, runId)))
}

interface RunTargetProps {
  readonly slug: string
  /** The run to show; null: the prompt's text. */
  readonly runId: string | null
  readonly children: ReactNode
}

/** A test run named in a line of text: a link to its address, or a button where it opens in place. */
export function RunLink({ slug, runId, className, testId, children }: RunTargetProps & { readonly className: string; readonly testId?: string }) {
  const place = usePromptPlace()
  if (place) {
    return (
      <button type="button" className={cn('text-left', className)} data-testid={testId} onClick={() => place.openRun(runId)}>
        {children}
      </button>
    )
  }
  return <Link href={promptsHref(slug, runId)} className={className} data-testid={testId}>{children}</Link>
}

/** The same as a quiet button: "See the running test", "Keep editing". */
export function RunButton({ slug, runId, children }: RunTargetProps) {
  const place = usePromptPlace()
  if (place) {
    return (
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => place.openRun(runId)}>{children}</Button>
    )
  }
  return <Button asChild variant="outline" className={OUTLINE_BUTTON}><Link href={promptsHref(slug, runId)}>{children}</Link></Button>
}
