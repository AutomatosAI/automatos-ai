'use client'

import { useWorkspace } from '@/components/workspace-provider'
import { KeyCard } from '@/components/models/key-card/key-card'
import { isSaaS } from '@/lib/auth-edition'

/**
 * PRD-222 US-013 (W1·S3) — the power-up: the shared key card (components/models/key-card, PRD-287 D12) where
 * onboarding and the trial-ended banner draw it.
 *
 * Rendered in chat after the BOOM moment (onboarding.stage === 'powerup'), and by US-014's exhausted banner (pass
 * `embedded` to skip the stage gate). Framed as continuation, never a paywall: "keep Auto running on your business".
 * The card is not told a provider, so the person picks one (OpenRouter recommended); it saves through the shared key
 * save (`POST /api/keys`, which performs a live provider test) and renders that result in-flow, the provider's own
 * error text and all, then the save's follow-up (PRD-287 R16). A key that passed reads the workspace again, so the
 * converted trial and the unlocked catalogue show.
 *
 * Both callers are hosted-edition surfaces (PRD-233 S7: the power-up and plan pitch; the local edition has no
 * powerup step, F188), so the gate is here, at the callers' side; the card itself is in every edition.
 */
export function PowerUpCard({ embedded = false }: { embedded?: boolean }) {
  const { workspace, refreshWorkspace } = useWorkspace()

  if (!isSaaS) return null
  if (!embedded && workspace?.onboarding?.stage !== 'powerup') return null

  return <KeyCard dismissible testIdPrefix="power-up" onSaved={() => void refreshWorkspace?.()} />
}
