'use client'

/**
 * PRD-293 §4.3 (US-301, US-302) — what the address shows, and its replacement when it must go elsewhere: an old
 * `/settings?tab=` link goes to its section's address with its other parameters and its hash; an unknown section,
 * or one the person does not have, goes to `/settings`. It is replaced in place (`router.replace`), as the Command
 * Center's old links are, so Back never returns to it. Nothing is judged until the person is known.
 */
import { useEffect } from 'react'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'

import { settingsAddressOf } from '@/lib/settings/sections'
import type { SettingsAddress, SettingsPerson } from '@/lib/settings/sections'

/** The hash the address carries (`#model-limit`); the server has none. */
function currentHash(): string {
  return typeof window === 'undefined' ? '' : window.location.hash
}

/** The address as the person may see it, or null while the person is not yet known. */
export function useSettingsAddress(person: SettingsPerson | null): SettingsAddress | null {
  const pathname = usePathname()
  const params = useSearchParams()
  const router = useRouter()
  const address = person ? settingsAddressOf({ pathname, params, hash: currentHash() }, person) : null
  const target = address?.kind === 'replace' ? address.href : null

  useEffect(() => {
    if (target) router.replace(target)
  }, [target, router])

  return address
}
