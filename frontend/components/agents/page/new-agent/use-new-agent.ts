'use client'

/**
 * PRD-291 §4.6, D15 — the New agent form's state and its create.
 *
 * The form is one draft part of the page: with anything typed or chosen, leaving asks Save, Discard or Stay,
 * and Save there is the create (then the person goes where they were going). Create agent makes the same
 * call, and once the part is clean, opens the new agent on General through the guarded navigation, so
 * nothing is asked. A refused create keeps what was typed and says why beside the form.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { useSessionModeOn } from '@/components/agents/use-session-mode'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { agentHref } from '@/lib/agents/agent-address'
import { apiClient } from '@/lib/api-client'
import { DraftRefusal, refusalOf } from '@/components/shared/page/draft/draft-model'
import { useDraft, useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { useLeaveNavigate } from '@/components/shared/page/draft/leave-guard'
import { PART_LABEL, REQUIRED_MESSAGES, notCreated } from './new-agent-copy'
import { EMPTY_NEW_AGENT, createAgentPayload, createdAgentIdOf, hasValues, missingFields } from './new-agent-model'
import type { NewAgentValues, RequiredField } from './new-agent-model'

const PART_ID = 'new-agent'
const NO_TABS: readonly [] = []

interface Created {
  readonly id: number
  /** True when Create agent made it, so the page opens it; false when the leave question's Save did. */
  readonly open: boolean
}

export interface NewAgentState {
  readonly values: NewAgentValues
  /** null until session mode is known; the Runtime choice is drawn only when true (O4). */
  readonly sessionModeOn: boolean | null
  /** The required fields to mark, once the person has tried to create. */
  readonly missing: readonly RequiredField[]
  readonly creating: boolean
  /** The sentence of a create that failed; null otherwise. */
  readonly refusal: string | null
  setValue<K extends keyof NewAgentValues>(key: K, value: NewAgentValues[K]): void
  submit(): Promise<void>
}

/** The create: refuses with the first missing field's sentence; resolves with the new agent's number. */
function useCreate(values: NewAgentValues, sessionModeOn: boolean | null) {
  const queryClient = useQueryClient()
  return useCallback(async (): Promise<number> => {
    const missing = missingFields(values)
    if (missing.length > 0) throw new DraftRefusal(REQUIRED_MESSAGES[missing[0]])
    const id = createdAgentIdOf(await apiClient.createAgent(createAgentPayload(values, sessionModeOn)))
    if (id === null) throw new Error('The create answered without an agent number')
    void queryClient.invalidateQueries({ queryKey: agentQueryKeys.agents })
    return id
  }, [values, sessionModeOn, queryClient])
}

/** Opens the agent Create agent made, once the page has nothing unsaved (so the leave question stays shut). */
function useOpenCreated(created: Created | null) {
  const navigate = useLeaveNavigate()
  const { dirty } = useDraft()
  const sent = useRef(false)
  useEffect(() => {
    if (!created?.open || dirty || sent.current) return
    sent.current = true
    navigate(agentHref(created.id))
  }, [created, dirty, navigate])
}

/** Create agent: marks the missing fields instead of calling; one create at a time, and none once made. */
function useSubmit(values: NewAgentValues, done: boolean, attempt: (open: boolean) => Promise<void>, markMissing: () => void) {
  const [creating, setCreating] = useState(false)
  const submit = useCallback(async () => {
    if (creating || done) return
    if (missingFields(values).length > 0) {
      markMissing()
      return
    }
    setCreating(true)
    try {
      await attempt(true)
    } catch (error) {
      console.error('[agent page] creating the agent failed', error)
    } finally {
      setCreating(false)
    }
  }, [attempt, creating, done, markMissing, values])
  return { creating, submit }
}

export function useNewAgent(): NewAgentState {
  const sessionModeOn = useSessionModeOn()
  const [values, setValues] = useState<NewAgentValues>(EMPTY_NEW_AGENT)
  const [tried, setTried] = useState(false)
  const [refusal, setRefusal] = useState<string | null>(null)
  const [created, setCreated] = useState<Created | null>(null)
  const create = useCreate(values, sessionModeOn)

  const attempt = useCallback(async (open: boolean) => {
    setTried(true)
    setRefusal(null)
    try {
      setCreated({ id: await create(), open })
    } catch (error) {
      if (!(error instanceof DraftRefusal)) setRefusal(notCreated(refusalOf(error)))
      throw error
    }
  }, [create])

  useDraftPart({
    id: PART_ID, area: NO_TABS, label: PART_LABEL,
    dirty: created === null && hasValues(values),
    save: () => attempt(false),
    discard: () => setValues(EMPTY_NEW_AGENT),
  })
  useOpenCreated(created)
  const { creating, submit } = useSubmit(values, created !== null, attempt, () => setTried(true))

  const setValue = useCallback(<K extends keyof NewAgentValues>(key: K, value: NewAgentValues[K]) => {
    setValues((prev) => ({ ...prev, [key]: value }))
  }, [])

  return { values, sessionModeOn, missing: tried ? missingFields(values) : [], creating, refusal, setValue, submit }
}
