'use client'

/**
 * PRD-301 §4.7 (US-301) — under Studio, *Make it yours* (/looks) is Settings › You › Look: Studio's own look is
 * edited there, so the page is replaced with that section's address instead of showing the core's note.
 *
 * Only while the chosen style is Studio itself. Classic keeps the note, and an installed theme keeps its own look
 * editor, or the note when it has none, failed or is narrower than its width: exactly as before.
 */
import { useRouter } from 'next/navigation'
import { useEffect } from 'react'

import { MainLayout } from '@/components/layout/main-layout'
import { useUiStyleOptional } from '@/contexts/ui-style-context'
import { settingsSectionHref } from '@/lib/settings/sections'
import { STUDIO_STYLE } from '@/lib/ui-style'

/** Settings › You › Look. */
export const STUDIO_LOOK_HREF = settingsSectionHref('look')

/** True while the chosen style is Studio: not Classic, and not an installed theme (even one that failed). */
export function useOpensStudioLook(): boolean {
  return useUiStyleOptional()?.style === STUDIO_STYLE
}

/** Replaces the address with You › Look; the frame draws nothing in the meantime. */
export function OpenStudioLook() {
  const router = useRouter()
  useEffect(() => {
    router.replace(STUDIO_LOOK_HREF)
  }, [router])
  return <MainLayout>{null}</MainLayout>
}
