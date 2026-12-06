'use client'

import { useCallback, useEffect, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import type {
  ConnectorConnectionView,
  InstalledPackView,
  StarterPackView,
} from './connector-types'

function parseJsonObject(raw: string): Record<string, unknown> | null {
  const trimmed = raw.trim()
  if (!trimmed) return {}
  try {
    const parsed = JSON.parse(trimmed)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null
  } catch {
    return null
  }
}

export function useCustomConnectors() {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [packs, setPacks] = useState<InstalledPackView[]>([])
  const [connections, setConnections] = useState<ConnectorConnectionView[]>([])
  const [starters, setStarters] = useState<StarterPackView[]>([])
  const [showEditor, setShowEditor] = useState(false)
  const [packJson, setPackJson] = useState('')
  const [selectedCredId, setSelectedCredId] = useState('')
  const [agentIdsInput, setAgentIdsInput] = useState('')
  const [dryRunArgs, setDryRunArgs] = useState('')
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [dryRunOutput, setDryRunOutput] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    const [packsRes, connRes, catRes] = await Promise.allSettled([
      apiClient.get<{ packs: InstalledPackView[] }>('/api/partner-packs'),
      apiClient.get<{ connections: ConnectorConnectionView[] }>('/api/partner-packs/connections'),
      apiClient.get<{ starters: StarterPackView[] }>('/api/partner-packs/catalog'),
    ])
    if (packsRes.status === 'rejected') {
      setAvailable(false)
      return
    }
    setPacks(packsRes.value?.packs ?? [])
    setConnections(connRes.status === 'fulfilled' ? (connRes.value?.connections ?? []) : [])
    setStarters(catRes.status === 'fulfilled' ? (catRes.value?.starters ?? []) : [])
    setAvailable(true)
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const handleInstall = async () => {
    setStatusMsg(null)
    const parsed = parseJsonObject(packJson)
    const name = parsed ? String(parsed.name || '').trim() : ''
    const credId = Number(selectedCredId)
    if (!parsed || !name || !Number.isFinite(credId) || credId <= 0) {
      setStatusMsg('Provide valid pack JSON with a "name" and select a workspace connection.')
      return
    }
    const agents = agentIdsInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n > 0)
    setBusy(true)
    try {
      await apiClient.put(`/api/partner-packs/${encodeURIComponent(name)}`, {
        pack: parsed,
        credential_id: credId,
        agents,
      })
      setShowEditor(false)
      setStatusMsg(`Installed custom connector "${name}".`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to install pack')
    } finally {
      setBusy(false)
    }
  }

  const handleRemove = async (name: string) => {
    setBusy(true)
    try {
      await apiClient.delete(`/api/partner-packs/${encodeURIComponent(name)}`)
      setStatusMsg(`Removed custom connector "${name}".`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : `Failed to remove "${name}"`)
    } finally {
      setBusy(false)
    }
  }

  const handleDryRun = async (pack: InstalledPackView) => {
    const readOp = (pack.operation_details ?? []).find(
      (op) => op.method === 'GET' && op.risk === 'read' && Boolean(op.tool),
    )
    if (!readOp || !readOp.tool) {
      setDryRunOutput('No read-only GET operation available for dry-run in this pack.')
      return
    }
    const argsObj = parseJsonObject(dryRunArgs)
    if (argsObj === null) {
      setDryRunOutput('Dry-run arguments must be a valid JSON object.')
      return
    }
    setBusy(true)
    setDryRunOutput(null)
    try {
      const res = await apiClient.post<{ fenced_preview?: string; result?: unknown }>(
        `/api/partner-packs/${encodeURIComponent(pack.name)}/dry-run`,
        { tool: readOp.tool, operation: readOp.name, arguments: argsObj },
      )
      setDryRunOutput(res?.fenced_preview || JSON.stringify(res?.result ?? {}, null, 2))
    } catch (err: unknown) {
      setDryRunOutput(err instanceof Error ? err.message : 'Dry-run failed')
    } finally {
      setBusy(false)
    }
  }

  return {
    available,
    packs,
    connections,
    starters,
    showEditor,
    setShowEditor,
    packJson,
    setPackJson,
    selectedCredId,
    setSelectedCredId,
    agentIdsInput,
    setAgentIdsInput,
    dryRunArgs,
    setDryRunArgs,
    statusMsg,
    setStatusMsg,
    dryRunOutput,
    busy,
    handleInstall,
    handleRemove,
    handleDryRun,
  }
}
