'use client'

/**
 * PRD-287 §4.5 item 5 and D21 — nothing stops unseen. Switching the limit on, and taking a model off
 * the list, first ask the route for its preview (no `confirm`): the agents that would stop and the move
 * to the workspace's default it offers. The person reads it in a dialog and confirms, with or without
 * the move. Switching it off stops nobody, so it is one plain confirm.
 *
 * A route's refusal is shown in its own sentence (`detail`, the error's message): in the dialog when one
 * is open, else in the section. Nothing is swallowed.
 */
import { useState } from 'react'
import { toast } from 'sonner'

import { SWITCHED_OFF, SWITCHED_ON, TAKEN_OFF, movedAgents } from './limit-copy'
import type { LimitChange, LimitRead, ListedModel, PendingChange } from './limit-types'
import { PREVIEW_ONLY, removeFromLimit, switchLimit } from './use-model-limit'

export interface LimitChangeFlow {
  pending: PendingChange | null
  busy: boolean
  /** The last route's refusal, in its own words; null when none. */
  error: string | null
  askSwitch: (on: boolean) => void
  askRemove: (model: ListedModel) => void
  confirm: (moveAgents: boolean) => void
  cancel: () => void
}

export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

const DONE_WORDS: Readonly<Record<PendingChange['kind'], string>> = {
  'switch-on': SWITCHED_ON,
  'switch-off': SWITCHED_OFF,
  remove: TAKEN_OFF,
}

/** The confirmed request for a pending change. */
function confirmed(pending: PendingChange, moveAgents: boolean): Promise<LimitChange> {
  if (pending.kind === 'switch-off') return switchLimit(false, { confirm: true, move_agents: false })
  const options = { confirm: true, move_agents: moveAgents }
  if (pending.kind === 'switch-on') return switchLimit(true, options)
  return removeFromLimit([pending.model], options)
}

function announce(pending: PendingChange, answer: LimitChange): void {
  const moved = answer.moved.length > 0 ? ` ${movedAgents(answer.moved.length)}` : ''
  toast.success(`${DONE_WORDS[pending.kind]}${moved}`)
}

export function useLimitChange(read: LimitRead | null, refresh: () => void): LimitChangeFlow {
  const [pending, setPending] = useState<PendingChange | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const run = async (request: () => Promise<void>) => {
    setBusy(true)
    setError(null)
    try {
      await request()
    } catch (refusal) {
      setError(messageOf(refusal))
    } finally {
      setBusy(false)
    }
  }

  const askSwitch = (on: boolean) => {
    if (!on) {
      setError(null)
      setPending({ kind: 'switch-off' })
      return
    }
    const startsWith = read?.models ?? []
    void run(async () => {
      const answer = await switchLimit(true, PREVIEW_ONLY)
      setPending({ kind: 'switch-on', preview: answer.preview, startsWith })
    })
  }

  const askRemove = (model: ListedModel) => {
    void run(async () => {
      const answer = await removeFromLimit([model], PREVIEW_ONLY)
      setPending({ kind: 'remove', model, preview: answer.preview })
    })
  }

  const confirm = (moveAgents: boolean) => {
    if (!pending) return
    void run(async () => {
      const answer = await confirmed(pending, moveAgents)
      announce(pending, answer)
      setPending(null)
      refresh()
    })
  }

  const cancel = () => {
    setPending(null)
    setError(null)
  }

  return { pending, busy, error, askSwitch, askRemove, confirm, cancel }
}
