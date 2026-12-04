'use client'

import { MainLayout } from '@/components/layout/main-layout'
import { ActivityPage as ActivityCommandCentre } from '@/components/activity/activity-page'
import { CommandCenterShell } from '@/components/command-center/command-center-shell'
import { useCommandCenterRedirect } from '@/components/command-center/use-command-center-address'
import { usePageAPI } from '@/hooks/use-page-api'
import { useIsStudio } from '@/hooks/use-studio-theme'

/**
 * The Command Center: Summary at `/command-center`, and the other six sections at `/command-center/<section>`
 * (./[...section]/page.tsx draws this same page). Each style reads its section from the address
 * (lib/command-center/sections.ts).
 */
export default function CommandCenterPage() {
  usePageAPI('activity')
  const isStudio = useIsStudio()
  // PRD-292 §4.1 (US-102): an old `?tab=` link goes to its section's address, an old link to one Playbook run to
  // the run viewer, and an unknown section to /command-center, all in place, before anything is drawn.
  const replacing = useCommandCenterRedirect()

  if (replacing) return null

  // PRD-244 (two styles, two tones), PRD-246 US-007: the style alone picks the page, at every width. The Studio
  // style renders the shell; the Classic style renders the ActivityPage, which carries the same seven sections in
  // its own style.
  if (isStudio) {
    return (
      <MainLayout fullBleed>
        <CommandCenterShell />
      </MainLayout>
    )
  }

  return (
    <MainLayout>
      <ActivityCommandCentre />
    </MainLayout>
  )
}
