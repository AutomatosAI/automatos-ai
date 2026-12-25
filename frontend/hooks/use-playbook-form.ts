'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { useCreatePlaybook, useUpdatePlaybook } from './use-playbook-api'
import { apiClient } from '@/lib/api-client'
import { toast } from 'sonner'
import type { PlaybookFormStep, PlaybookFormValues } from '@/components/workflows/create-playbook-modal'
import { firstGateProblem, toApiGate } from '@/components/workflows/review-gate/gate-rules'
import type { ReviewGate } from '@/components/workflows/review-gate/types'

/** A step as GET /api/workflow-recipes/{id} returns it: the keys the Playbook editor reads. */
export interface ApiPlaybookStep {
  step_id?: string
  order?: number
  agent_id?: number | string | null
  prompt_template?: string
  pass_to?: string
  error_handling?: string
  pre_exec?: string
  /** Set only on a step that is not an agent step, such as `generate_document`. */
  type?: string
  review_gate?: ReviewGate | null
}

/**
 * One form step in the API's shape. A step with no review gate sends no `review_gate` key (PRD-298),
 * and only a loaded step that had a `type` sends one back: a step made in the form has none.
 */
function apiStepOf(step: PlaybookFormStep, index: number) {
  return {
    step_id: step.step_id || `step-${index + 1}`,
    order: step.order ?? index + 1,
    agent_id: typeof step.agent_id === 'string' ? parseInt(step.agent_id, 10) : step.agent_id,
    prompt_template: step.prompt_template,
    ...(step.pass_to ? { pass_to: step.pass_to } : {}),
    ...(step.pre_exec ? { pre_exec: step.pre_exec } : {}),
    error_handling: step.error_handling || 'stop',
    ...(step.review_gate ? { review_gate: toApiGate(step.review_gate) } : {}),
    ...(step.type ? { type: step.type } : {}),
  }
}

/** The same step as template_definition lists it. */
function definitionStepOf(s: ReturnType<typeof apiStepOf>) {
  return {
    step_id: s.step_id,
    order: s.order,
    agent_id: s.agent_id,
    prompt_template: s.prompt_template,
    error_handling: s.error_handling,
    ...(s.pass_to ? { pass_to: s.pass_to } : {}),
    ...(s.pre_exec ? { pre_exec: s.pre_exec } : {}),
    ...(s.review_gate ? { review_gate: s.review_gate } : {}),
    ...(s.type ? { type: s.type } : {}),
  }
}

/** A stored Playbook's steps as the editor holds them; a step's review gate loads with it (PRD-298). */
export function formStepsFromApi(steps: readonly ApiPlaybookStep[] | null | undefined): PlaybookFormStep[] {
  return (steps || []).map((step, idx) => ({
    step_id: step.step_id || `step-${idx + 1}`,
    order: step.order ?? idx + 1,
    agent_id: step.agent_id != null ? String(step.agent_id) : '',
    prompt_template: step.prompt_template || '',
    pass_to: step.pass_to,
    error_handling: step.error_handling || 'stop',
    pre_exec: step.pre_exec || '',
    ...(step.review_gate ? { review_gate: toApiGate(step.review_gate) } : {}),
    ...(step.type ? { type: step.type } : {}),
  }))
}

/** An inputs or outputs schema as the editor holds it, in JSON text; undefined when the text is no object. */
function schemaOf(text: string): Record<string, unknown> | undefined {
  try {
    const parsed: unknown = JSON.parse(text)
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : undefined
  } catch {
    return undefined
  }
}

/** Whether a schema names anything. */
function namesAny(schema: Record<string, unknown> | null | undefined): boolean {
  return schema != null && Object.keys(schema).length > 0
}

/**
 * Transforms frontend PlaybookFormValues into the API request body
 * expected by POST /api/workflow-recipes
 */
function transformFormToApiPayload(data: PlaybookFormValues) {
  // Generate a slug-style template_id from the playbook name
  const templateId = data.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    + '-' + Date.now().toString(36)

  const inputs = schemaOf(data.inputs)
  const outputs = schemaOf(data.outputs)

  // Build steps array with required fields
  const steps = data.steps.map(apiStepOf)

  // Build template_definition from steps (backend expects this)
  const templateDefinition = { steps: steps.map(definitionStepOf), version: '1.0' }

  // Build execution_config matching backend expectations (timeouts in seconds)
  const executionConfig = {
    mode: data.execution_config.mode,
    max_retries: data.execution_config.max_retries,
    per_step_timeout: Math.round(data.execution_config.timeout_per_step / 1000),
    total_timeout: Math.round(data.execution_config.total_timeout / 1000),
    auto_learning: data.execution_config.auto_learning,
    ...(data.execution_config.mode === 'parallel' ? { parallel_limit: data.execution_config.parallel_limit } : {}),
    memory_isolation: data.execution_config.memory_isolation,
  }

  // Build schedule_config (only include if not manual with empty config)
  const scheduleConfig = {
    type: data.schedule_config.type,
    ...(data.schedule_config.type === 'cron' && data.schedule_config.cron_expression
      ? { cron_expression: data.schedule_config.cron_expression }
      : {}),
    ...(data.schedule_config.type === 'cron' && data.schedule_config.enabled !== undefined
      ? { enabled: data.schedule_config.enabled }
      : {}),
    ...(data.schedule_config.type === 'trigger'
      ? { trigger_config: data.schedule_config.trigger_config || {} }
      : {}),
  }

  return {
    template_id: templateId,
    name: data.name.trim(),
    description: data.description.trim(),
    template_definition: templateDefinition,
    steps,
    ...(namesAny(inputs) ? { inputs } : {}),
    ...(namesAny(outputs) ? { outputs } : {}),
    execution_config: executionConfig,
    schedule_config: scheduleConfig,
    tags: [],
    is_public: true,
  }
}

/** What an edit is laid over: the stored Playbook (GET /api/workflow-recipes/{id}). */
interface StoredPlaybook {
  inputs?: Record<string, unknown> | null
  outputs?: Record<string, unknown> | null
  execution_config?: Record<string, unknown> | null
  schedule_config?: Record<string, unknown> | null
}

/**
 * The body of an edit (PUT /api/workflow-recipes/{id}): only what the editor edits,
 * laid over the playbook's stored settings (F242, night 7b). The editor rebuilt
 * execution_config and schedule_config from its own fields, and the server keeps
 * them as sent, so a save dropped the owner's "wait for me"
 * (execution_config.wait_for_me), switched a timer that was off back on
 * (schedule_config.enabled) and lost its timezone. It also sent a fresh
 * template_id, emptied the tags and made the playbook public again.
 *
 * The server keeps a field an edit does not name, so inputs that were all removed are sent as an empty schema. A
 * Playbook that has none stored is sent none: the editor holds "{}" for it, which is nothing the person removed.
 */
function editPayload(data: PlaybookFormValues, stored: StoredPlaybook | null) {
  const made = transformFormToApiPayload(data)
  const inputs = schemaOf(data.inputs)
  const outputs = schemaOf(data.outputs)
  return {
    name: made.name,
    description: made.description,
    template_definition: made.template_definition,
    steps: made.steps,
    ...(inputs && (namesAny(inputs) || namesAny(stored?.inputs)) ? { inputs } : {}),
    ...(outputs && (namesAny(outputs) || namesAny(stored?.outputs)) ? { outputs } : {}),
    execution_config: { ...(stored?.execution_config ?? {}), ...made.execution_config },
    schedule_config: { ...(stored?.schedule_config ?? {}), ...made.schedule_config },
  }
}

/**
 * Validates form data before submission.
 * Returns null if valid, or an error message string if invalid.
 */
function validateFormData(data: PlaybookFormValues): string | null {
  // Name validation
  if (!data.name || data.name.trim().length < 3) {
    return 'Playbook name must be at least 3 characters'
  }

  // Steps validation
  if (!data.steps || data.steps.length === 0) {
    return 'At least one workflow step is required'
  }

  for (let i = 0; i < data.steps.length; i++) {
    const step = data.steps[i]
    if (!step.agent_id) {
      return `Step ${i + 1} must have an agent assigned`
    }
    if (!step.prompt_template || step.prompt_template.trim().length === 0) {
      return `Step ${i + 1} must have a prompt template`
    }
  }

  // PRD-298 §4.2: never send a review gate the backend would refuse.
  const gateProblem = firstGateProblem(data.steps)
  if (gateProblem) return gateProblem

  // JSON schema validation
  if (data.inputs && data.inputs.trim() !== '{}') {
    try {
      JSON.parse(data.inputs)
    } catch {
      return 'Input schema contains invalid JSON'
    }
  }

  if (data.outputs && data.outputs.trim() !== '{}') {
    try {
      JSON.parse(data.outputs)
    } catch {
      return 'Output schema contains invalid JSON'
    }
  }

  return null
}

export interface UsePlaybookFormReturn {
  isSubmitting: boolean
  lastSavedWebhookId: string | null
  submitPlaybook: (data: PlaybookFormValues, onSuccess?: Saved) => Promise<void>
  updatePlaybook: (playbookId: string, data: PlaybookFormValues, onSuccess?: Saved) => Promise<void>
}

/** Told of a save that worked, with the webhook address's id when the Playbook has one. */
type Saved = (webhookId?: string) => void

/** What the server's answer to a save says of the Playbook it saved. */
interface SaveAnswer {
  recipe?: { template_id?: string; schedule_config?: { webhook_id?: string } | null }
}

/** What a save says when it is done, or when it failed. */
interface SaveWords {
  done: string
  doneText: (name: string) => string
  failed: string
  fallback: string
}

const CREATED: SaveWords = {
  done: 'Playbook Created',
  doneText: (name) => `"${name}" has been created successfully.`,
  failed: 'Error Creating Playbook',
  fallback: 'Failed to create playbook. Please try again.',
}

const UPDATED: SaveWords = {
  done: 'Playbook Updated',
  doneText: (name) => `"${name}" has been updated successfully.`,
  failed: 'Error Updating Playbook',
  fallback: 'Failed to update playbook. Please try again.',
}

/** A failed save's words: the server's, or the fallback. */
function failureText(err: unknown, fallback: string): string {
  if (err instanceof Error) return err.message
  if (typeof err === 'object' && err !== null && 'detail' in err) return String((err as { detail: unknown }).detail)
  return fallback
}

/** Sends one save and says how it went; keeps what the server answered of the saved Playbook. */
async function saveAndSay(
  data: PlaybookFormValues,
  send: () => Promise<unknown>,
  words: SaveWords,
  keep: (answer: SaveAnswer['recipe']) => void,
  stillThisForm: () => boolean,
  onSuccess?: Saved,
): Promise<void> {
  try {
    const result = (await send()) as SaveAnswer | null
    if (stillThisForm()) keep(result?.recipe)
    toast(words.done, { description: words.doneText(data.name) })
    if (stillThisForm()) onSuccess?.(result?.recipe?.schedule_config?.webhook_id)
  } catch (err: unknown) {
    toast.error(words.failed, { description: failureText(err, words.fallback) })
  }
}

/**
 * The Playbook this form has saved: its webhook address's id, and, for a new one, the address a further save changes.
 * Forgotten when the form closes, so the next new Playbook starts empty. Each opening and closing is counted, so an
 * answer to a save started before is known as old (`sinceNow`).
 */
function useSavedPlaybook(open: boolean) {
  const [webhookId, setWebhookId] = useState<string | null>(null)
  const [createdId, setCreatedId] = useState<string | null>(null)
  const opening = useRef(0)

  useEffect(() => {
    opening.current += 1
    if (open) return
    setWebhookId(null)
    setCreatedId(null)
  }, [open])

  const keepWebhookId = useCallback((answer: SaveAnswer['recipe']) => {
    const id = answer?.schedule_config?.webhook_id
    if (id) setWebhookId(id)
  }, [])
  const keepCreated = useCallback((answer: SaveAnswer['recipe']) => {
    keepWebhookId(answer)
    if (answer?.template_id) setCreatedId(answer.template_id)
  }, [keepWebhookId])

  /** From now: whether the form has stayed as it is, neither closed nor opened again. */
  const sinceNow = useCallback(() => {
    const startedIn = opening.current
    return () => opening.current === startedIn
  }, [])

  return { webhookId, createdId, keepWebhookId, keepCreated, sinceNow }
}

/**
 * Hook for managing playbook form submission.
 * Handles validation, API call, toast notifications, and query invalidation.
 */
export function usePlaybookForm(open = true): UsePlaybookFormReturn {
  const createPlaybookMutation = useCreatePlaybook()
  const updatePlaybookMutation = useUpdatePlaybook()
  const [isSubmitting, setIsSubmitting] = useState(false)
  const { webhookId, createdId, keepWebhookId, keepCreated, sinceNow } = useSavedPlaybook(open)

  const save = useCallback(
    async (
      data: PlaybookFormValues, send: () => Promise<unknown>, words: SaveWords,
      keep: (answer: SaveAnswer['recipe']) => void, onSuccess?: Saved,
    ) => {
      const validationError = validateFormData(data)
      if (validationError) {
        toast.error('Validation Error', { description: validationError })
        return
      }
      setIsSubmitting(true)
      try {
        await saveAndSay(data, send, words, keep, sinceNow(), onSuccess)
      } finally {
        setIsSubmitting(false)
      }
    },
    [sinceNow]
  )

  // F242: an edit is laid over the playbook's settings as they are stored now.
  const updatePlaybook = useCallback(
    (playbookId: string, data: PlaybookFormValues, onSuccess?: Saved) =>
      save(data, async () => {
        const stored = (await apiClient.getWorkflowRecipeById(playbookId)) as StoredPlaybook | null
        return updatePlaybookMutation.mutateAsync({ playbookId, playbookData: editPayload(data, stored) })
      }, UPDATED, keepWebhookId, onSuccess),
    [updatePlaybookMutation, save, keepWebhookId]
  )

  // PRD-319 US-107: once the new Playbook exists, saving again changes it.
  const submitPlaybook = useCallback(
    (data: PlaybookFormValues, onSuccess?: Saved) =>
      createdId
        ? updatePlaybook(createdId, data, onSuccess)
        : save(data, () => createPlaybookMutation.mutateAsync(transformFormToApiPayload(data)), CREATED, keepCreated, onSuccess),
    [createdId, createPlaybookMutation, save, keepCreated, updatePlaybook]
  )

  return {
    isSubmitting,
    lastSavedWebhookId: webhookId,
    submitPlaybook,
    updatePlaybook,
  }
}
