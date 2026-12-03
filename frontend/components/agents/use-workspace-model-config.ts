'use client'

/**
 * PRD-287 §4.5 item 3 and D23 — a new agent's model_config starts on the workspace's default: the model Auto
 * runs on in this workspace, which is the install's default while Auto still follows it. It is read the way
 * the Models tab reads it (`useDefaultModel`). Until the read answers, and when it fails, the config starts
 * on the install's default as before (`getDefaultModelConfig`). A model the person has picked is never
 * replaced by a read that lands later.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { Dispatch, SetStateAction } from 'react'

import { useDefaultModel } from '@/components/settings/models/use-default-model'
import { getDefaultModelConfig } from '@/lib/llm-defaults'
import type { LLMDefaults } from '@/lib/llm-defaults'

export function useWorkspaceModelConfig(): readonly [LLMDefaults, Dispatch<SetStateAction<LLMDefaults>>, () => void] {
  const { route } = useDefaultModel()
  const provider = route?.provider ?? ''
  const modelId = route?.model_id ?? ''
  const [config, setConfig] = useState<LLMDefaults>(() => getDefaultModelConfig())
  const edited = useRef(false)

  useEffect(() => {
    if (!edited.current && provider && modelId) setConfig((prev) => ({ ...prev, provider, model_id: modelId }))
  }, [provider, modelId])

  const change = useCallback<Dispatch<SetStateAction<LLMDefaults>>>((next) => {
    edited.current = true
    setConfig(next)
  }, [])
  const reset = useCallback(() => {
    edited.current = false
    setConfig(getDefaultModelConfig(provider && modelId ? { provider, model_id: modelId } : undefined))
  }, [provider, modelId])
  return [config, change, reset] as const
}
