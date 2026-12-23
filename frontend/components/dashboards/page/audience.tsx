'use client'

/**
 * PRD-300 §5.4 (US-211, US-212) — who can see a dashboard, in words and with its icon, as the cards and the bar draw
 * it: "Managers only" with a shield, or "Everyone in <workspace>" with people. Nothing else: a dashboard is never
 * private to one person and never public.
 */
import { Shield, Users } from 'lucide-react'

import { MANAGERS_ONLY, everyoneIn } from '@/lib/dashboards/labels'
import type { Audience } from '@/lib/dashboards/types'

/** "Managers only" or "Everyone in Acme". */
export function audienceWords(audience: Audience, workspace: string): string {
  return audience === 'managers' ? MANAGERS_ONLY : everyoneIn(workspace)
}

export function AudienceIcon({ audience, className = 'h-3.5 w-3.5' }: { audience: Audience; className?: string }) {
  const Icon = audience === 'managers' ? Shield : Users
  return <Icon aria-hidden className={`flex-none ${className}`} />
}
