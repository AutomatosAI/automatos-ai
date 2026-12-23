'use client'

import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { testCredential } from '@/lib/api/credentials'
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

async function fetchConnectorBundle(knownEnabled: boolean) {
  if (knownEnabled) {
    const [packsRes, connRes, catRes] = await Promise.allSettled([
      apiClient.get<{ packs: InstalledPackView[] }>('/api/partner-packs'),
      apiClient.get<{ connections: ConnectorConnectionView[] }>('/api/partner-packs/connections'),
      apiClient.get<{ starters: StarterPackView[] }>('/api/partner-packs/catalog'),
    ])
    if (packsRes.status === 'rejected') return null
    return {
      packs: packsRes.value?.packs ?? [],
      connections: connRes.status === 'fulfilled' ? (connRes.value?.connections ?? []) : [],
      starters: catRes.status === 'fulfilled' ? (catRes.value?.starters ?? []) : [],
    }
  }
  let packsRes: { packs?: InstalledPackView[] } | null
  try {
    packsRes = await apiClient.get<{ packs: InstalledPackView[] }>('/api/partner-packs')
  } catch {
    return null
  }
  const [connRes, catRes] = await Promise.allSettled([
    apiClient.get<{ connections: ConnectorConnectionView[] }>('/api/partner-packs/connections'),
    apiClient.get<{ starters: StarterPackView[] }>('/api/partner-packs/catalog'),
  ])
  return {
    packs: packsRes?.packs ?? [],
    connections: connRes.status === 'fulfilled' ? (connRes.value?.connections ?? []) : [],
    starters: catRes.status === 'fulfilled' ? (catRes.value?.starters ?? []) : [],
  }
}

async function submitPackInstall(packJson: string, selectedCredId: string, agentIdsInput: string) {
  const parsed = parseJsonObject(packJson)
  const name = parsed ? String(parsed.name || '').trim() : ''
  const credId = Number(selectedCredId)
  if (!parsed || !name || !Number.isFinite(credId) || credId <= 0) {
    return { ok: false, message: 'Provide valid pack JSON with a "name" and select a workspace connection.' }
  }
  const agents = agentIdsInput.split(',').map((s) => Number(s.trim())).filter((n) => Number.isInteger(n) && n > 0)
  await apiClient.put(`/api/partner-packs/${encodeURIComponent(name)}`, {
    pack: parsed,
    credential_id: credId,
    agents,
  })
  return { ok: true, message: `Installed custom connector "${name}".` }
}

async function executePackDryRun(pack: InstalledPackView, dryRunArgs: string): Promise<string> {
  const readOp = (pack.operation_details ?? []).find(
    (op) => op.method === 'GET' && op.risk === 'read' && Boolean(op.tool),
  )
  if (!readOp || !readOp.tool) return 'No read-only GET operation available for dry-run in this pack.'
  const argsObj = parseJsonObject(dryRunArgs)
  if (argsObj === null) return 'Dry-run arguments must be a valid JSON object.'
  const res = await apiClient.post<{ fenced_preview?: string; result?: unknown }>(
    `/api/partner-packs/${encodeURIComponent(pack.name)}/dry-run`,
    { tool: readOp.tool, operation: readOp.name, arguments: argsObj },
  )
  return res?.fenced_preview || JSON.stringify(res?.result ?? {}, null, 2)
}

async function executeConnectionTest(conn: ConnectorConnectionView): Promise<string> {
  const res = await testCredential(conn.id)
  return res.success
    ? `Connection "${conn.name}" passed: ${res.message}`
    : `Connection "${conn.name}" check failed: ${res.message}`
}

function useBusyRunner(setBusy: (b: boolean) => void) {
  return async (fn: () => Promise<void>) => {
    setBusy(true)
    try {
      await fn()
    } finally {
      setBusy(false)
    }
  }
}

function useConnectionTester(refresh: () => Promise<void>, setStatusMsg: (m: string | null) => void) {
  const [testingCredId, setTestingCredId] = useState<number | null>(null)
  const handleTestConnection = (conn: ConnectorConnectionView) => {
    setTestingCredId(conn.id)
    setStatusMsg(null)
    return executeConnectionTest(conn)
      .then((msg) => { setStatusMsg(msg); return refresh() })
      .catch((err: unknown) => setStatusMsg(err instanceof Error ? err.message : `Failed to test "${conn.name}"`))
      .finally(() => setTestingCredId(null))
  }
  return { testingCredId, handleTestConnection }
}

function useConnectorDraftState() {
  const [showEditor, setShowEditor] = useState(false)
  const [showNewConnection, setShowNewConnection] = useState(false)
  const [packJson, setPackJson] = useState('')
  const [selectedCredId, setSelectedCredId] = useState('')
  const [agentIdsInput, setAgentIdsInput] = useState('')
  const [dryRunArgs, setDryRunArgs] = useState('')
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [dryRunOutput, setDryRunOutput] = useState<string | null>(null)
  return {
    showEditor, setShowEditor, showNewConnection, setShowNewConnection,
    packJson, setPackJson, selectedCredId, setSelectedCredId,
    agentIdsInput, setAgentIdsInput, dryRunArgs, setDryRunArgs,
    statusMsg, setStatusMsg, dryRunOutput, setDryRunOutput,
  }
}

export function useCustomConnectors(enabled?: boolean | null) {
  const [available, setAvailable] = useState<boolean | null>(enabled === false ? false : null)
  const [packs, setPacks] = useState<InstalledPackView[]>([])
  const [connections, setConnections] = useState<ConnectorConnectionView[]>([])
  const [starters, setStarters] = useState<StarterPackView[]>([])
  const [busy, setBusy] = useState(false)
  const draft = useConnectorDraftState()
  const withBusy = useBusyRunner(setBusy)

  const refresh = useCallback(async () => {
    if (enabled === null) return
    if (enabled === false) { setAvailable(false); return }
    const bundle = await fetchConnectorBundle(enabled === true)
    if (!bundle) return setAvailable(false)
    setPacks(bundle.packs); setConnections(bundle.connections); setStarters(bundle.starters); setAvailable(true)
  }, [enabled])

  useEffect(() => { void refresh() }, [refresh])
  const { testingCredId, handleTestConnection } = useConnectionTester(refresh, draft.setStatusMsg)

  const handleInstall = () => withBusy(async () => {
    draft.setStatusMsg(null)
    try {
      const outcome = await submitPackInstall(draft.packJson, draft.selectedCredId, draft.agentIdsInput)
      if (outcome.ok) { draft.setShowEditor(false); await refresh() }
      draft.setStatusMsg(outcome.message)
    } catch (err: unknown) { draft.setStatusMsg(err instanceof Error ? err.message : 'Failed to install pack') }
  })

  /** Rejects when it was refused, after saying so in a toast: the question that asked lies over the status line. */
  const handleRemove = (name: string) => withBusy(async () => {
    try {
      await apiClient.delete(`/api/partner-packs/${encodeURIComponent(name)}`)
      draft.setStatusMsg(`Removed custom connector "${name}".`); await refresh()
    } catch (err: unknown) { toast.error(err instanceof Error ? err.message : `Failed to remove "${name}"`); throw err }
  })

  const handleDryRun = (pack: InstalledPackView) => withBusy(async () => {
    draft.setDryRunOutput(null)
    try { draft.setDryRunOutput(await executePackDryRun(pack, draft.dryRunArgs)) }
    catch (err: unknown) { draft.setDryRunOutput(err instanceof Error ? err.message : 'Dry-run failed') }
  })

  return {
    available, packs, connections, starters, busy, testingCredId,
    handleTestConnection, refresh, handleInstall, handleRemove, handleDryRun, ...draft,
  }
}

export type CustomConnectorsState = ReturnType<typeof useCustomConnectors>
