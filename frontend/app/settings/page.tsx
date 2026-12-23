'use client'

import { SettingsPage as SettingsShellPage } from '@/components/settings/shell/settings-page'

/**
 * PRD-293 §4.3 (US-301) — Settings: the list of the person's sections beside the open one. `/settings` opens the
 * first section the person has (the list itself on a phone); each section is `/settings/<section>`
 * (./[...section]/page.tsx draws this same page). An old `/settings?tab=` link is replaced with its section's
 * address (lib/settings/sections.ts).
 */
export default function SettingsPage() {
  return <SettingsShellPage />
}
