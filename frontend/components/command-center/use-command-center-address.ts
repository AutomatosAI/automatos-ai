'use client'

import { useEffect } from 'react'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'

import {
  COMMAND_CENTER_HREF,
  legacyCommandCenterHref,
  openExecutionHref,
  sectionFromPath,
  type CommandCenterSection,
} from '@/lib/command-center/sections'

/**
 * PRD-292 §4.1 (US-103) — the Command Center section the address names, in both styles. Moving between sections is
 * navigation, so Back, Forward and a reload keep the section. An address that names no section shows Summary
 * (`useCommandCenterRedirect` replaces it).
 */
export function useCommandCenterSection(): CommandCenterSection {
  return sectionFromPath(usePathname()).section
}

/**
 * PRD-292 §4.1 (US-101, US-102) — where the address must go instead, or null when it stands. It is replaced in place
 * (`router.replace`), as an old Agent Management link is (app/agents/page.tsx), so Back never returns to it:
 * - an old link to one Playbook run (`?openExecution=`) → the live run viewer;
 * - an old `?tab=` link → its section's address, the other parameters kept;
 * - an unknown section (`/command-center/nowhere`) → `/command-center`.
 * The page draws nothing while it is replaced.
 */
export function useCommandCenterRedirect(): string | null {
  const pathname = usePathname()
  const params = useSearchParams()
  const router = useRouter()
  const target =
    openExecutionHref(params) ??
    legacyCommandCenterHref(params) ??
    (sectionFromPath(pathname).replace ? COMMAND_CENTER_HREF : null)

  useEffect(() => {
    if (target) router.replace(target)
  }, [target, router])

  return target
}
