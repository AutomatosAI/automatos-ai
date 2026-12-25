'use client'

/**
 * Which Playbook dialog is open, and for which Playbook: the state behind
 * `PlaybookDialogs`, shared by the Classic library (`playbooks-tab.tsx`) and the
 * Studio library (`assignments/studio/playbooks-body.tsx`).
 *
 * Light on purpose: it calls no data hook, so a library can hold it at render
 * and load the dialogs themselves only when one opens.
 */

import { useCallback, useMemo, useState } from 'react'
import { formStepsFromApi, type ApiPlaybookStep } from '@/hooks/use-playbook-form'
import type { PlaybookFormValues } from './create-playbook-modal'

/** A Playbook's stored run settings, as the API returns them (timeouts in seconds). */
export interface StoredExecutionConfig {
  mode?: string
  max_retries?: number
  per_step_timeout?: number
  total_timeout?: number
  auto_learning?: boolean
  auto_learn?: boolean
  parallel_limit?: number
  memory_isolation?: string
}

/** A Playbook's stored schedule, as the API returns it. */
export interface StoredScheduleConfig {
  type?: string
  cron_expression?: string
  trigger_config?: Record<string, unknown> | null
  webhook_id?: string
  enabled?: boolean
  /** The zone its times are in; none is UTC. */
  timezone?: string | null
}

/** The fields of a stored Playbook the dialogs read. Everything else passes through untouched. */
export interface DialogPlaybook {
  id?: string | number | null
  template_id?: string | null
  recipe_id?: string | null
  name?: string | null
  description?: string | null
  category?: string | null
  icon?: string | null
  inputs?: unknown
  outputs?: unknown
  steps?: unknown
  execution_config?: StoredExecutionConfig | null
  schedule_config?: StoredScheduleConfig | null
  is_system?: boolean
  is_marketplace_item?: boolean
}

/** One of: no dialog, a Playbook's details, a new Playbook, editing one, or confirming a delete. */
export type PlaybookDialogState =
  | { kind: 'closed' }
  | { kind: 'view'; playbook: DialogPlaybook }
  | { kind: 'create' }
  | {
      kind: 'edit'
      playbookId: string | undefined
      /** The Playbook's number, which its steps' versions are kept under (PRD-307); undefined when it is not the workspace's own. */
      playbookRowId: number | undefined
      initialData: PlaybookFormValues
    }
  | { kind: 'delete'; playbook: DialogPlaybook }

/** The state and the actions that move it, as `usePlaybookDialogState` returns them. */
export interface PlaybookDialogControls {
  state: PlaybookDialogState
  view: (playbook: DialogPlaybook) => void
  create: () => void
  edit: (playbook: DialogPlaybook) => void
  remove: (playbook: DialogPlaybook) => void
  close: () => void
}

const CLOSED: PlaybookDialogState = { kind: 'closed' }
const MS_PER_SECOND = 1000
const DEFAULT_STEP_TIMEOUT_SECONDS = 120
const DEFAULT_TOTAL_TIMEOUT_SECONDS = 600

/**
 * A Playbook's address in the API: its template id, else its number. The same
 * fallback the libraries use to run, edit and delete a Playbook.
 */
export function playbookAddress(playbook: Pick<DialogPlaybook, 'template_id' | 'id'>): string | undefined {
  return playbook.template_id || playbook.id?.toString()
}

/**
 * The number of a Playbook of the workspace's own, whose steps have versions (PRD-307): not a system one's, nor one
 * listed from the marketplace.
 */
export function ownPlaybookRowId(playbook: Pick<DialogPlaybook, 'id' | 'is_system' | 'is_marketplace_item'>): number | undefined {
  if (playbook.is_system || playbook.is_marketplace_item) return undefined
  const id = Number(playbook.id ?? NaN)
  return Number.isInteger(id) ? id : undefined
}

/**
 * The address the details dialog asks for suggestions and recent runs with:
 * its template id, else its recipe id (this fallback differs from `playbookAddress`
 * and is kept as the details dialog has always read it).
 */
export function viewQueryAddress(playbook: Pick<DialogPlaybook, 'template_id' | 'recipe_id'>): string | undefined {
  return playbook.template_id || playbook.recipe_id || undefined
}

function jsonText(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value || {}, null, 2)
}

function executionFormOf(stored: StoredExecutionConfig): PlaybookFormValues['execution_config'] {
  return {
    mode: stored.mode || 'sequential',
    max_retries: stored.max_retries ?? 3,
    timeout_per_step: (stored.per_step_timeout ?? DEFAULT_STEP_TIMEOUT_SECONDS) * MS_PER_SECOND,
    total_timeout: (stored.total_timeout ?? DEFAULT_TOTAL_TIMEOUT_SECONDS) * MS_PER_SECOND,
    auto_learning: stored.auto_learning ?? stored.auto_learn ?? true,
    parallel_limit: stored.parallel_limit ?? 5,
    memory_isolation: stored.memory_isolation || 'shared',
  }
}

function scheduleFormOf(stored: StoredScheduleConfig): PlaybookFormValues['schedule_config'] {
  return {
    type: stored.type || 'manual',
    cron_expression: stored.cron_expression || '',
    trigger_config: stored.trigger_config || {},
    webhook_id: stored.webhook_id,
    ...(stored.enabled === false ? { enabled: false } : {}),
    ...(stored.timezone ? { timezone: stored.timezone } : {}),
  }
}

/**
 * The Playbook editor's starting values for a stored Playbook: its steps (with
 * any review gate), its run settings (stored in seconds, edited in
 * milliseconds) and its schedule, with the editor's defaults for anything unset.
 */
export function editDataOf(playbook: DialogPlaybook): PlaybookFormValues {
  return {
    name: playbook.name || '',
    description: playbook.description || '',
    inputs: jsonText(playbook.inputs),
    outputs: jsonText(playbook.outputs),
    steps: formStepsFromApi(playbook.steps as readonly ApiPlaybookStep[] | null | undefined),
    execution_config: executionFormOf(playbook.execution_config || {}),
    schedule_config: scheduleFormOf(playbook.schedule_config || {}),
  }
}

/**
 * Holds which Playbook dialog is open. `edit` builds the editor's starting
 * values once, when it opens, and keeps them in state: the editor resets its
 * form whenever that object changes identity while it is open.
 */
export function usePlaybookDialogState(): PlaybookDialogControls {
  const [state, setState] = useState<PlaybookDialogState>(CLOSED)

  const view = useCallback((playbook: DialogPlaybook) => setState({ kind: 'view', playbook }), [])
  const create = useCallback(() => setState({ kind: 'create' }), [])
  const edit = useCallback((playbook: DialogPlaybook) => {
    setState({
      kind: 'edit', playbookId: playbookAddress(playbook), playbookRowId: ownPlaybookRowId(playbook),
      initialData: editDataOf(playbook),
    })
  }, [])
  const remove = useCallback((playbook: DialogPlaybook) => setState({ kind: 'delete', playbook }), [])
  const close = useCallback(() => setState(CLOSED), [])

  return useMemo(
    () => ({ state, view, create, edit, remove, close }),
    [state, view, create, edit, remove, close],
  )
}
