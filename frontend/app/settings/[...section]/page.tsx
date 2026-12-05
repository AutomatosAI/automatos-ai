'use client'

import SettingsPage from '../page'

/**
 * PRD-293 §4.3 (US-301) — every section of Settings, `/settings/<section>`, beside `/settings` (../page.tsx). The
 * same page reads the section from the address (lib/settings/sections.ts). One catch-all rather than a folder per
 * section, so an unknown address, or a section the person does not have, reaches the page too and is replaced with
 * `/settings`, never the 404 (D8). Profile and Notifications are sections here like the others.
 */
export default function SettingsSectionPage() {
  return <SettingsPage />
}
