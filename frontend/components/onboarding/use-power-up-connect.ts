'use client'

/**
 * The power-up card's key save: `POST /api/keys` (a live provider test), its result in words, and the
 * follow-up a passing key answers (PRD-287 R16). The raw key lives only in the request body: it is never
 * logged or stored here, and `onAccepted` lets the card drop it from its own state the moment it passes.
 *
 * A key that passed may have moved Auto, so every read that shows an agent's model is read again
 * (`refreshAgentReads`), as every other key form does.
 */
import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import type { KeyFollowUpFields } from '@/components/settings/models/agents/agent-move-types'
import { refreshAgentReads } from '@/components/settings/models/agents/use-move-agents'

interface KeySaveResponse extends KeyFollowUpFields {
  validation?: { valid: boolean; message: string } | null
}

export interface ConnectResult {
  ok: boolean
  message: string
}

export interface PowerUpConnect {
  submitting: boolean
  result: ConnectResult | null
  followUp: KeyFollowUpFields | null
  connect: (provider: string, key: string, onAccepted: () => void) => Promise<void>
}

export function usePowerUpConnect(): PowerUpConnect {
  const { refreshWorkspace } = useWorkspace()
  const queryClient = useQueryClient()
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState<ConnectResult | null>(null)
  const [followUp, setFollowUp] = useState<KeyFollowUpFields | null>(null)

  async function connect(provider: string, key: string, onAccepted: () => void) {
    if (submitting) return
    setSubmitting(true)
    setResult(null)
    setFollowUp(null)
    try {
      const res = await apiClient.post<KeySaveResponse>('/api/keys', { provider, api_key: key })
      const validation = res?.validation
      if (validation?.valid) {
        onAccepted()
        setResult({ ok: true, message: validation.message || 'Key validated.' })
        setFollowUp(res)
        refreshAgentReads(queryClient)
        await refreshWorkspace?.() // reflect the converted trial + unlocked catalog
      } else {
        setResult({
          ok: false,
          message: validation?.message || 'That key did not validate. Check it and try again.',
        })
      }
    } catch (err) {
      // Surface the failure without ever echoing the key.
      setResult({
        ok: false,
        message: err instanceof Error ? err.message : 'Could not reach the server. Try again.',
      })
    } finally {
      setSubmitting(false)
    }
  }

  return { submitting, result, followUp, connect }
}
