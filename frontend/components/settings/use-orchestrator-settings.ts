/**
 * The state behind Settings > Orchestrator (PRD-55): the orchestrator config (workspace.settings.orchestrator + the Auto
 * agent), its saves, the connected channels and the heartbeat's Run Now. Moved out
 * of SystemLLMSettingsTab.tsx unchanged (PRD-263 PR-1E-a) so each part fits the
 * length rule.
 */

import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { apiClient, type ApiHttpError } from '@/lib/api-client'
import { fetchPlatformDefaultRoute } from '@/lib/llm-defaults'
import { canonicalProvider } from '@/lib/api/model-policy'
import type { OrchestratorHeartbeatHistoryResponse } from '@/hooks/use-heartbeats-api'
import {
  ConnectedChannel,
  EMPTY_LLM_CONFIG,
  LLMValue,
  OrchestratorConfig,
  autoLLMDefaults,
  connectedChannelsFrom,
  fallbackOrchestratorConfig,
} from './orchestrator-settings-config'

const ORCHESTRATOR_ROUTE = '/api/workspaces/current/orchestrator'
const HEARTBEAT_HISTORY_ROUTE = '/api/heartbeat/orchestrator/history?limit=1'
const HEARTBEAT_RUN_FAILED = 'Failed to run orchestrator heartbeat'
/** The orchestrator field that holds Auto's thinking level (PRD-293 US-205). */
const THINKING_LEVEL_FIELD = 'thinking_level'
/** The status the server answers when Run now is past its rate limit: its message says why. */
const RATE_LIMITED = 429

type SetOrchConfig = (config: OrchestratorConfig | null) => void

/** What a save of the orchestrator settings answers: the settings as stored, Auto's LLM block included. */
interface SavedOrchestrator {
  orchestrator?: Partial<OrchestratorConfig>
}

/** The orchestrator config from the workspace API, and its field editors. */
export function useOrchestratorConfig() {
  const [orchConfig, setOrchConfig] = useState<OrchestratorConfig | null>(null)
  const [orchLoading, setOrchLoading] = useState(true)

  useEffect(() => {
    const loadOrchConfig = async () => {
      try {
        setOrchLoading(true)
        setOrchConfig(await apiClient.request<OrchestratorConfig>(ORCHESTRATOR_ROUTE))
      } catch (err) {
        console.error('Failed to load orchestrator config:', err)
        // Use defaults if endpoint not available
        setOrchConfig(fallbackOrchestratorConfig())
      } finally {
        setOrchLoading(false)
      }
    }
    loadOrchConfig()
  }, [])

  const handleOrchChange = (key: string, value: string | boolean) => {
    setOrchConfig((prev) => (prev ? { ...prev, [key]: value } : prev))
  }
  const handleLLMChange = (key: string, value: LLMValue) => {
    setOrchConfig((prev) =>
      prev ? { ...prev, llm: { ...(prev.llm || EMPTY_LLM_CONFIG), [key]: value } } : prev,
    )
  }
  const handleLLMPatch = (patch: Record<string, LLMValue>) => {
    setOrchConfig((prev) =>
      prev ? { ...prev, llm: { ...(prev.llm || EMPTY_LLM_CONFIG), ...patch } } : prev,
    )
  }
  const handleHeartbeatChange = (key: string, value: string | boolean | number) => {
    setOrchConfig((prev) =>
      prev ? { ...prev, heartbeat: { ...prev.heartbeat, [key]: value } } : prev,
    )
  }
  const handleHarnessChange = (key: string, value: string) => {
    setOrchConfig((prev) =>
      prev ? { ...prev, harness: { ...prev.harness, [key]: value } } : prev,
    )
  }
  return {
    orchConfig, setOrchConfig, orchLoading,
    handleOrchChange, handleLLMChange, handleLLMPatch, handleHeartbeatChange, handleHarnessChange,
  }
}

/**
 * Save LLM through the orchestrator endpoint (→ Auto agent model_config), and reset it to defaults.
 * PRD-293 US-205: the save sends `thinkingLevel` (`savedThinkingLevel`): Off for a model that takes no
 * level, so it is not kept for a later model. With none (no dial, or the answer is unknown) it sends no
 * `thinking_level` and the stored level stays as it is.
 */
export function useLLMSave(orchConfig: OrchestratorConfig | null, setOrchConfig: SetOrchConfig, thinkingLevel?: string) {
  const [selfSaving, setSelfSaving] = useState(false)

  const handleSaveLLM = async () => {
    if (!orchConfig?.llm) return
    // A blank model (the config could not be loaded, or none picked yet) is never saved over Auto's
    if (!orchConfig.llm.model_id) {
      toast.error('Pick a model before saving the LLM settings')
      return
    }
    try {
      setSelfSaving(true)
      const normalizedProvider = canonicalProvider(orchConfig.llm.provider) || orchConfig.llm.provider
      const llmPayload = { ...orchConfig.llm, provider: normalizedProvider }
      const level = thinkingLevel === undefined ? {} : { [THINKING_LEVEL_FIELD]: thinkingLevel }
      const body = JSON.stringify({ llm: llmPayload, ...level })
      const saved = await apiClient.request<SavedOrchestrator>(ORCHESTRATOR_ROUTE, { method: 'PUT', body })
      // PRD-287 US-303: the server's LLM block says whether Auto now follows the install's default
      if (saved?.orchestrator?.llm) setOrchConfig({ ...orchConfig, ...level, llm: saved.orchestrator.llm })
      toast.success('LLM settings saved')
    } catch (err) {
      toast.error('Failed to save LLM settings')
    } finally {
      setSelfSaving(false)
    }
  }

  // Reset LLM to the platform default: saving its pair keeps this workspace's Auto following it
  const handleReset = async () => {
    try {
      setSelfSaving(true)
      const llm = autoLLMDefaults(await fetchPlatformDefaultRoute())
      await apiClient.request(ORCHESTRATOR_ROUTE, { method: 'PUT', body: JSON.stringify({ llm }) })
      // Reload orchestrator config to get fresh values
      setOrchConfig(await apiClient.request<OrchestratorConfig>(ORCHESTRATOR_ROUTE))
      toast.success('LLM settings reset to defaults')
    } catch (err) {
      toast.error('Failed to reset LLM settings')
    } finally {
      setSelfSaving(false)
    }
  }
  return { selfSaving, handleSaveLLM, handleReset }
}

/**
 * Save the orchestrator settings: Soul, Heartbeat and HARNESS, and the thinking level
 * (`thinkingLevel`, `savedThinkingLevel`, PRD-293 US-205). With none the save sends no
 * `thinking_level`, and the stored level stays as it is.
 */
export function useOrchestratorSave(orchConfig: OrchestratorConfig | null, thinkingLevel?: string) {
  const [orchSaving, setOrchSaving] = useState(false)

  const handleSaveOrchestrator = async () => {
    if (!orchConfig) return
    try {
      setOrchSaving(true)
      // An llm block with no model (the config could not be loaded) is left out, not saved over Auto's
      const { llm, ...settings } = orchConfig
      const rest = Object.fromEntries(Object.entries(settings).filter(([key]) => key !== THINKING_LEVEL_FIELD))
      const level = thinkingLevel === undefined ? {} : { [THINKING_LEVEL_FIELD]: thinkingLevel }
      const payload = { ...rest, ...level, ...(llm?.model_id ? { llm } : {}) }
      await apiClient.request(ORCHESTRATOR_ROUTE, { method: 'PUT', body: JSON.stringify(payload) })
      toast.success('Orchestrator settings saved')
    } catch (err) {
      console.error('Failed to save orchestrator settings:', err)
      toast.error('Failed to save orchestrator settings')
    } finally {
      setOrchSaving(false)
    }
  }
  return { orchSaving, handleSaveOrchestrator }
}

/** The connected channels, for the notification and approval dropdowns. */
export function useConnectedChannels(): ConnectedChannel[] {
  const [connectedChannels, setConnectedChannels] = useState<ConnectedChannel[]>([])

  useEffect(() => {
    Promise.all([
      apiClient.request<any>('/api/workspaces/current/integrations').catch(() => ({})),
      apiClient.request<any>('/api/channels').catch(() => []),
    ]).then(([integrations, channels]) => {
      setConnectedChannels(connectedChannelsFrom(integrations, channels))
    })
  }, [])
  return connectedChannels
}

/** The orchestrator heartbeat's last result (history answers `{results, total}`), and Run Now. */
export function useOrchestratorHeartbeatRun() {
  const [heartbeatRunning, setHeartbeatRunning] = useState(false)
  const [lastHeartbeatResult, setLastHeartbeatResult] = useState<any>(null)

  useEffect(() => {
    apiClient.request<OrchestratorHeartbeatHistoryResponse>(HEARTBEAT_HISTORY_ROUTE)
      .then((data) => {
        if (data?.results?.[0]) setLastHeartbeatResult(data.results[0])
      })
      .catch((err) => {
        console.error('Failed to load the last orchestrator heartbeat result:', err)
      })
  }, [])

  const runHeartbeatNow = async () => {
    setHeartbeatRunning(true)
    try {
      const result = await apiClient.request<any>('/api/heartbeat/orchestrator/run', {
        method: 'POST',
      })
      setLastHeartbeatResult(result)
      toast.success('Orchestrator heartbeat executed')
    } catch (err) {
      console.error('Failed to run orchestrator heartbeat:', err)
      const refused = err as ApiHttpError
      toast.error(refused?.status === RATE_LIMITED && refused.message ? refused.message : HEARTBEAT_RUN_FAILED)
    } finally {
      setHeartbeatRunning(false)
    }
  }
  return { heartbeatRunning, lastHeartbeatResult, runHeartbeatNow }
}
