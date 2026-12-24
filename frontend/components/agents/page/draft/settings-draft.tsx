'use client'

/**
 * PRD-291 §4.5 — the settings part: one form for the fields General, Model and Tools share, saved as one
 * part of the page's Save (the shared draft registry) through the popup's two calls (the agent's update, then
 * its model_config).
 *
 * The form is read once the agent and its model_config have loaded. While it holds no change, a newer read
 * (a poll, another tab's save) replaces it; while it holds one, nothing overwrites the person's edit. After
 * a save the saved values are the new baseline and the page stays open.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'

import type { RuntimeFields } from '@/components/agents/runtime-section'
import type { ToolIdsUpdate } from '@/components/agents/tools-picker/agent-tools-picker'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { joinWords } from '@/components/shared/page/page-copy'
import { useUpdateAgentConfig } from '@/hooks/use-agent-api'
import { useUpdateAgentModelConfig } from '@/hooks/use-model-api'
import type { AgentPageTab } from '@/lib/agents/agent-address'
import { AGENT_TAB_LABELS } from '../agent-page-copy'
import type { PageAgent } from '../agent-page-types'
import {
  agentUpdatePayload, dirtyFieldsOf, dirtySettingsTabs, isAgentUpdateField, settingsFormOf,
} from './settings-draft-model'
import type { AppAccessMode, SettingsField, SettingsForm } from './settings-draft-model'

export type { AgentModelConfig, AppAccessMode, SettingsField, SettingsForm } from './settings-draft-model'

export const SETTINGS_PART_ID = 'settings'
export const NAME_REQUIRED = 'Agent name is required'

export interface SettingsDraft {
  /** The form as the person has it now. */
  readonly form: SettingsForm
  /** The form as last loaded or saved. */
  readonly saved: SettingsForm
  /** The fields that differ from `saved`, so a tab can mark each "Changed". */
  readonly dirtyFields: readonly SettingsField[]
  /** The tabs those fields are on ('general', 'model', 'tools'). */
  readonly dirtyTabs: readonly AgentPageTab[]
  setField<K extends SettingsField>(key: K, value: SettingsForm[K]): void
  /** One runtime or session field: the Model tab's Runtime choice and session fields write through it. */
  setRuntimeField<K extends keyof RuntimeFields>(key: K, value: RuntimeFields[K]): void
  /** One model_config key; `AgentModelField`'s `onFieldChange` takes it. */
  setModelConfig(key: string, value: unknown): void
  /** The Tools picker's `onChange`: changes the ticked ids from what they are when it lands. */
  updateToolIds: ToolIdsUpdate
  /** PRD-318 US-302.4 (D1): atomically switches app access mode, clearing ticked ids when returning to 'all'. */
  setAppAccessMode(mode: AppAccessMode): void
}

const SettingsDraftContext = createContext<SettingsDraft | null>(null)

interface Baseline {
  readonly form: SettingsForm
  readonly saved: SettingsForm
  readonly originalAgentType: string
}

function baselineOf(agent: PageAgent, modelRead: unknown): Baseline {
  const form = settingsFormOf(agent, modelRead)
  return { form, saved: form, originalAgentType: agent.agent_type }
}

/** The form, its baseline, and a newer read taken in while the form holds no change. */
function useSettingsState(agent: PageAgent, modelRead: unknown) {
  const [state, setState] = useState<Baseline>(() => baselineOf(agent, modelRead))
  useEffect(() => {
    setState((prev) => {
      if (dirtyFieldsOf(prev.form, prev.saved).length > 0) return prev
      const next = baselineOf(agent, modelRead)
      return dirtyFieldsOf(next.form, prev.saved).length === 0 && next.originalAgentType === prev.originalAgentType ? prev : next
    })
  }, [agent, modelRead])
  return [state, setState] as const
}

type SetBaseline = (update: (prev: Baseline) => Baseline) => void

function useSettingsSetters(setState: SetBaseline) {
  const edit = useCallback((change: (form: SettingsForm) => SettingsForm) => {
    setState((prev) => ({ ...prev, form: change(prev.form) }))
  }, [setState])
  return useMemo(() => ({
    setField: <K extends SettingsField>(key: K, value: SettingsForm[K]) => edit((form) => ({ ...form, [key]: value })),
    setRuntimeField: <K extends keyof RuntimeFields>(key: K, value: RuntimeFields[K]) =>
      edit((form) => ({ ...form, runtime_fields: { ...form.runtime_fields, [key]: value } })),
    setModelConfig: (key: string, value: unknown) =>
      edit((form) => ({ ...form, model_config: { ...form.model_config, [key]: value } })),
    updateToolIds: ((update) => edit((form) => ({ ...form, assigned_tools: update(form.assigned_tools) }))) as ToolIdsUpdate,
    setAppAccessMode: (mode: AppAccessMode) =>
      edit((form) => ({
        ...form,
        app_access_mode: mode,
        assigned_tools: mode === 'all' ? [] : form.assigned_tools,
      })),
  }), [edit])
}

/** The part's save: the agent's update when one of its fields changed, then the model_config when it did. */
function useSettingsSave(agentId: number, state: Baseline, setState: SetBaseline) {
  const updateAgent = useUpdateAgentConfig()
  const updateModel = useUpdateAgentModelConfig()
  return async () => {
    const { form, saved, originalAgentType } = state
    const fields = dirtyFieldsOf(form, saved)
    if (fields.includes('name') && !form.name.trim()) throw new DraftRefusal(NAME_REQUIRED)
    if (fields.some(isAgentUpdateField)) {
      await updateAgent.mutateAsync({ agentId: String(agentId), config: agentUpdatePayload(form, saved, originalAgentType) })
      setState((prev) => ({ ...prev, saved: { ...form, model_config: prev.saved.model_config } }))
    }
    if (fields.includes('model_config')) {
      await updateModel.mutateAsync({ agentId, modelConfig: { ...form.model_config } })
      setState((prev) => ({ ...prev, saved: { ...prev.saved, model_config: form.model_config } }))
    }
  }
}

export interface SettingsDraftProviderProps {
  readonly agent: PageAgent
  /** `GET /api/agents/{id}/model-config`'s answer, loaded. */
  readonly modelRead: unknown
  readonly children: ReactNode
}

export function SettingsDraftProvider({ agent, modelRead, children }: SettingsDraftProviderProps) {
  const [state, setState] = useSettingsState(agent, modelRead)
  const setters = useSettingsSetters(setState)
  const save = useSettingsSave(agent.id, state, setState)
  const dirtyFields = useMemo(() => dirtyFieldsOf(state.form, state.saved), [state])
  const dirtyTabs = useMemo(() => dirtySettingsTabs(state.form, state.saved), [state])
  useDraftPart({
    id: SETTINGS_PART_ID,
    area: dirtyTabs,
    label: joinWords(dirtyTabs.map((tab) => AGENT_TAB_LABELS[tab])),
    dirty: dirtyTabs.length > 0,
    save,
    discard: () => setState((prev) => ({ ...prev, form: prev.saved })),
  })
  const value = useMemo<SettingsDraft>(
    () => ({ form: state.form, saved: state.saved, dirtyFields, dirtyTabs, ...setters }),
    [state, dirtyFields, dirtyTabs, setters],
  )
  return <SettingsDraftContext.Provider value={value}>{children}</SettingsDraftContext.Provider>
}

/** The shared settings form. Only inside the open agent of the agent page. */
export function useSettingsDraft(): SettingsDraft {
  const draft = useContext(SettingsDraftContext)
  if (!draft) throw new Error('useSettingsDraft must be used inside the open agent (SettingsDraftProvider)')
  return draft
}
