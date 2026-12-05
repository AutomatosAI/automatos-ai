'use client'

/**
 * PRD-293 §4.1, §4.5, US-213 — Settings when a read it is drawn from failed: the failed card, saying which read in
 * plain words, with Retry, in place of the list and the section. Which sections a person has is decided from the
 * open workspace (the person's role) and the server's edition read, so the page never draws a list from a guess.
 *
 * - The workspace's first read failed: Retry reads the workspace again. The edition read waits on the workspace
 *   (its route asks for a member), so without this the page would say "Loading settings…" for ever.
 * - The edition read failed: Retry reads it again.
 * While a read is out the page shows its loading state (the person is not known yet, ./use-settings-person.ts).
 */
import type { ReactNode } from 'react'

import { LoadFailedCard } from '@/components/shared/page/load-states'
import { useWorkspace } from '@/components/workspace-provider'

import { EDITION_NOT_READ, SETTINGS_TITLE, WORKSPACE_NOT_READ } from './settings-copy'
import { useSettingsEdition } from './use-settings-edition'

export const SETTINGS_FAILED_TEST_ID = 'settings-failed'

interface FailedRead {
  readonly detail: string
  readonly retry: () => void
}

function useFailedRead(): FailedRead | null {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  const edition = useSettingsEdition()
  if (!workspace && !isLoading && error) return { detail: WORKSPACE_NOT_READ, retry: () => { void refreshWorkspace() } }
  if (edition.failed) return { detail: EDITION_NOT_READ, retry: edition.retry }
  return null
}

export function SettingsEditionGate({ children }: { readonly children: ReactNode }) {
  const failed = useFailedRead()
  if (!failed) return <>{children}</>
  return (
    <div className="w-full p-4 md:p-8">
      <LoadFailedCard name={SETTINGS_TITLE} detail={failed.detail} onRetry={failed.retry} testId={SETTINGS_FAILED_TEST_ID} />
    </div>
  )
}
