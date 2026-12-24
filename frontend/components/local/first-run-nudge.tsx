'use client'

/**
 * PRD-233 S3 — local-edition first-run nudge.
 *
 * The local edition boots with a seeded workspace (starter roster, demo
 * Playbook, welcome Deliverable) but no language model: nothing answers until
 * the operator stores an LLM key. This banner says so on the landing surface
 * (chat), and only when the key lists are POSITIVELY empty — an unknown state
 * (request failed, still loading) renders nothing rather than nagging on a
 * guess. Dismissal is remembered per browser in localStorage (try/catch —
 * storage may be unavailable).
 *
 * Reads the two queries Settings → Models already runs, under the SAME query
 * keys, so saving a key there hides the nudge without a reload. No new
 * api-client methods. SaaS: never renders, never fetches.
 *
 * PRD-315 5.6: the chat draws it above its message box, in the page's flow
 * (`floating={false}`), with the card that comes after it as `otherwise`
 * (components/onboarding/first-run-card.tsx). A theme's chat draws it with no
 * props: over the top of whatever hosts it.
 */

import { useEffect, useState, type ReactNode } from 'react'
import Link from 'next/link'
import { useQuery } from '@tanstack/react-query'
import { KeyRound, X } from 'lucide-react'
import { apiClient } from '@/lib/api-client'
import { isLocal } from '@/lib/auth-edition'
import { SETTINGS_MODELS_PATH } from '@/lib/settings/models-links'
import { cn } from '@/lib/utils'

export const FIRST_RUN_NUDGE_STORAGE_KEY = 'automatos:local-first-run-nudge:dismissed'
export const FIRST_RUN_NUDGE_SETTINGS_HREF = SETTINGS_MODELS_PATH
export const FIRST_RUN_NUDGE_MESSAGE = 'Add an LLM key to bring Auto to life'
export const FIRST_RUN_NUDGE_LINK_LABEL = 'Settings → Models'

interface ApiKeyOut {
  id: number
  provider: string
  is_active: boolean
  /** PRD-287 D26: `works`, `refused` (its provider turned it down) or `not_checked`. */
  check_status?: string
}

interface PlatformKeyStatus {
  platform_keys: Record<string, { configured: boolean } | undefined>
}

function readDismissed(): boolean {
  try {
    return window.localStorage.getItem(FIRST_RUN_NUDGE_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

function persistDismissed(): void {
  try {
    window.localStorage.setItem(FIRST_RUN_NUDGE_STORAGE_KEY, '1')
  } catch {
    // Storage unavailable (private mode, blocked) — the dismissal lasts this render only.
  }
}

/** True when the workspace has a usable LLM key: its own, active and not refused, or a platform-level one. */
export function hasAnyLlmKey(
  keys: ApiKeyOut[] | undefined,
  platform: PlatformKeyStatus | undefined,
): boolean {
  const byok = (keys ?? []).some((key) => key.is_active && key.check_status !== 'refused')
  const platformConfigured = Object.values(platform?.platform_keys ?? {}).some(
    (entry) => entry?.configured === true,
  )
  return byok || platformConfigured
}

export interface FirstRunNudgeProps {
  /** Over the top of its host, taking no room (the default), or in the flow where it is put. */
  readonly floating?: boolean
  /** Drawn in its place when it has nothing to say. */
  readonly otherwise?: ReactNode
}

export function FirstRunNudge({ floating = true, otherwise = null }: FirstRunNudgeProps) {
  // Start hidden and read storage after mount, so hydration never flashes a
  // banner the operator already dismissed.
  const [dismissed, setDismissed] = useState(true)
  useEffect(() => {
    setDismissed(readDismissed())
  }, [])

  const armed = isLocal && !dismissed

  const keys = useQuery<ApiKeyOut[]>({
    queryKey: ['api-keys'],
    queryFn: () => apiClient.get<ApiKeyOut[]>('/api/keys'),
    enabled: armed,
  })
  const platform = useQuery<PlatformKeyStatus>({
    queryKey: ['platform-key-status'],
    queryFn: () => apiClient.get<PlatformKeyStatus>('/api/keys/platform-status'),
    enabled: armed,
  })

  if (armed && (keys.isLoading || platform.isLoading)) return null
  if (!armed || !keys.isSuccess || !platform.isSuccess) return <>{otherwise}</>
  if (hasAnyLlmKey(keys.data, platform.data)) return <>{otherwise}</>

  const dismiss = () => {
    persistDismissed()
    setDismissed(true)
  }

  const banner = (
    // As wide as its words, up to the screen's width less a margin (floating) or
    // its place's width: the words wrap inside it instead of running past an edge.
    <div
      role="status"
      aria-live="polite"
      data-testid="first-run-nudge"
      className={cn(
        'flex w-max items-center gap-3 rounded-2xl border border-border bg-background/95 px-4 py-2 text-sm shadow-lg backdrop-blur sm:rounded-full',
        floating ? 'absolute left-1/2 top-3 max-w-[calc(100vw-2rem)] -translate-x-1/2' : 'max-w-full',
      )}
    >
      <KeyRound className="h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
      <span className="min-w-0">{FIRST_RUN_NUDGE_MESSAGE}</span>
      <Link
        href={FIRST_RUN_NUDGE_SETTINGS_HREF}
        data-testid="first-run-nudge-link"
        className="shrink-0 font-medium underline underline-offset-4 hover:text-foreground"
      >
        {FIRST_RUN_NUDGE_LINK_LABEL}
      </Link>
      <button
        type="button"
        aria-label="Dismiss"
        data-testid="first-run-nudge-dismiss"
        onClick={dismiss}
        className="shrink-0 rounded-full p-1 text-muted-foreground transition-colors hover:text-foreground"
      >
        <X className="h-4 w-4" aria-hidden="true" />
      </button>
    </div>
  )
  if (!floating) return banner
  return (
    // Zero-height anchor: overlays the top of whichever chat layout hosts it
    // without taking space from it. Inline flex/height beat a host's
    // `> * { flex: 1 }` rule.
    <div className="relative z-30" style={{ flex: '0 0 auto', height: 0 }}>
      {banner}
    </div>
  )
}
