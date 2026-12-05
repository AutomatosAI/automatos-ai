'use client'

/**
 * PRD-293 §4.1, §4.5, US-213 — Settings when the server's edition read failed: the failed card with Retry, in
 * place of the list and the section. Which sections a person has is decided from that read, so the page never
 * draws a list from a guess. While the read is out the page shows its loading state (the person is not known yet,
 * ./use-settings-person.ts).
 */
import type { ReactNode } from 'react'

import { LoadFailedCard } from '@/components/shared/page/load-states'

import { SETTINGS_TITLE } from './settings-copy'
import { useSettingsEdition } from './use-settings-edition'

export const SETTINGS_FAILED_TEST_ID = 'settings-failed'

export function SettingsEditionGate({ children }: { readonly children: ReactNode }) {
  const edition = useSettingsEdition()
  if (!edition.failed) return <>{children}</>
  return (
    <div className="w-full p-4 md:p-8">
      <LoadFailedCard name={SETTINGS_TITLE} onRetry={edition.retry} testId={SETTINGS_FAILED_TEST_ID} />
    </div>
  )
}
