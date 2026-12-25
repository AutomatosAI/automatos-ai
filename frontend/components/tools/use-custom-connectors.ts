'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { testCredential } from '@/lib/api/credentials'
import type {
  ConnectorConnectionView,
  InstalledPackView,
  StarterPackView,
} from './connector-types'
import { isHiddenStatus, LOAD_FAILED_LINE } from './developer-parts'
import { formatAgentIdsError, parseAgentIdsInput, type McpWorkspaceAgent } from './mcp-connector-types'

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

function normalizeWorkspaceAgents(raw: unknown): McpWorkspaceAgent[] {
  const rows = Array.isArray(raw)
    ? raw
    : Array.isArray((raw as { items?: unknown } | null)?.items)
      ? (raw as { items: unknown[] }).items
      : []
  const agents: McpWorkspaceAgent[] = []
  for (const row of rows as Array<{ id?: number | string; name?: string | null }>) {
    const id = typeof row?.id === 'number' ? row.id : Number(row?.id)
    if (!Number.isInteger(id) || id <= 0) continue
    agents.push({ id, name: row?.name?.trim() || `Agent #${id}` })
  }
  return agents
}

async function fetchWorkspaceAgents(): Promise<McpWorkspaceAgent[]> {
  try {
    if (typeof apiClient.getAgents !== 'function') return []
    return normalizeWorkspaceAgents(await apiClient.getAgents())
  } catch {
    return []
  }
}

type ConnectorBundleResult =
  | {
      readonly kind: 'ok'
      readonly packs: InstalledPackView[]
      readonly connections: ConnectorConnectionView[]
      readonly starters: StarterPackView[]
      readonly agents: McpWorkspaceAgent[]
    }
  | { readonly kind: 'hidden' }
  | { readonly kind: 'error' }

async function fetchConnectorBundle(knownEnabled: boolean): Promise<ConnectorBundleResult> {
  if (knownEnabled) {
    let packsRes: { packs?: InstalledPackView[] } | null = null
    let packsErr: unknown = null
    const [, connRes, catRes, agents] = await Promise.all([
      apiClient.get<{ packs: InstalledPackView[] }>('/api/partner-packs').then(
        (res) => { packsRes = res },
        (err) => { packsErr = err },
      ),
      apiClient.get<{ connections: ConnectorConnectionView[] }>('/api/partner-packs/connections').catch(() => null),
      apiClient.get<{ starters: StarterPackView[] }>('/api/partner-packs/catalog').catch(() => null),
      fetchWorkspaceAgents(),
    ])
    if (packsErr !== null || packsRes === null) {
      return isHiddenStatus(packsErr) ? { kind: 'hidden' } : { kind: 'error' }
    }
    return {
      kind: 'ok',
      packs: (packsRes as { packs?: InstalledPackView[] }).packs ?? [],
      connections: connRes?.connections ?? [],
      starters: catRes?.starters ?? [],
      agents,
    }
  }
  let packsRes: { packs?: InstalledPackView[] }
  try {
    packsRes = await apiClient.get<{ packs: InstalledPackView[] }>('/api/partner-packs')
  } catch (err) {
    return isHiddenStatus(err) ? { kind: 'hidden' } : { kind: 'error' }
  }
  const [connRes, catRes, agents] = await Promise.all([
    apiClient.get<{ connections: ConnectorConnectionView[] }>('/api/partner-packs/connections').catch(() => null),
    apiClient.get<{ starters: StarterPackView[] }>('/api/partner-packs/catalog').catch(() => null),
    fetchWorkspaceAgents(),
  ])
  return {
    kind: 'ok',
    packs: packsRes?.packs ?? [],
    connections: connRes?.connections ?? [],
    starters: catRes?.starters ?? [],
    agents,
  }
}

async function submitPackInstall(
  packJson: string,
  selectedCredId: string,
  agentIdsInput: string,
  workflows: boolean,
  originalName: string | null,
) {
  const parsed = parseJsonObject(packJson)
  const name = parsed ? String(parsed.name || '').trim() : ''
  const credId = Number(selectedCredId)
  if (!parsed || !name || !Number.isFinite(credId) || credId <= 0) {
    return { ok: false, message: 'Provide valid pack JSON with a "name" and select a workspace connection.' }
  }
  if (originalName !== null && name !== originalName) {
    return {
      ok: false,
      message: `Edit cannot rename "${originalName}" to "${name}". Remove the connector and install the new name.`,
    }
  }
  const { ids: agents, invalidTokens } = parseAgentIdsInput(agentIdsInput)
  if (invalidTokens.length > 0) {
    return { ok: false, message: formatAgentIdsError(invalidTokens) }
  }
  await apiClient.put(`/api/partner-packs/${encodeURIComponent(name)}`, {
    pack: parsed,
    credential_id: credId,
    agents,
    workflows,
  })
  return {
    ok: true,
    message: originalName !== null ? `Saved custom connector "${name}".` : `Installed custom connector "${name}".`,
  }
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
  return async <T,>(fn: () => Promise<T>): Promise<T> => {
    setBusy(true)
    try {
      return await fn()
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
  const [editingPack, setEditingPack] = useState<InstalledPackView | null>(null)
  const [showNewConnection, setShowNewConnection] = useState(false)
  const [packJson, setPackJson] = useState('')
  const [selectedCredId, setSelectedCredId] = useState('')
  const [agentIdsInput, setAgentIdsInput] = useState('')
  const [workflows, setWorkflows] = useState(false)
  const [dryRunArgs, setDryRunArgs] = useState('')
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [dryRunOutput, setDryRunOutput] = useState<string | null>(null)
  const resetDraft = () => {
    setEditingPack(null)
    setPackJson('')
    setSelectedCredId('')
    setAgentIdsInput('')
    setWorkflows(false)
  }
  return {
    showEditor, setShowEditor, editingPack, setEditingPack, showNewConnection, setShowNewConnection,
    packJson, setPackJson, selectedCredId, setSelectedCredId,
    agentIdsInput, setAgentIdsInput, workflows, setWorkflows, dryRunArgs, setDryRunArgs,
    statusMsg, setStatusMsg, dryRunOutput, setDryRunOutput, resetDraft,
  }
}

type DraftState = ReturnType<typeof useConnectorDraftState>
type BusyRunner = ReturnType<typeof useBusyRunner>

// Must stay aligned with RESERVED_PACK_NAMES in orchestrator/modules/tools/partner/pack.py.
const RESERVED_PACK_NAMES = new Set(['platform', 'workspace', 'composio', 'widget', 'telemetry'])

function slugFromQuery(raw: string, existingNames: ReadonlySet<string>): string {
  const cleaned = raw.trim().toLowerCase().replace(/[^a-z0-9]+/g, '').slice(0, 20)
  const rawSlug = cleaned.length >= 2 && /^[a-z]/.test(cleaned) ? cleaned : `api${cleaned}`.slice(0, 20)
  const base = RESERVED_PACK_NAMES.has(rawSlug) ? `${rawSlug}api`.slice(0, 20) : rawSlug
  if (!existingNames.has(base)) return base
  for (let n = 2; n < 100; n += 1) {
    const suffix = `_${n}`
    const candidate = `${base.slice(0, 20 - suffix.length)}${suffix}`
    if (!existingNames.has(candidate)) return candidate
  }
  return `${base.slice(0, 16)}_new`
}

function scaffoldPackJson(title: string, existingNames: ReadonlySet<string>): string {
  const cleanTitle = title.trim().slice(0, 80)
  return JSON.stringify(
    {
      schema: 'automatos-partner-pack/v2',
      name: slugFromQuery(cleanTitle, existingNames),
      title: cleanTitle,
      version: '1.0.0',
      auth_driver: 'generic_api',
      tools: [],
    },
    null,
    2,
  )
}

function applyEditDraft(draft: DraftState, pack: InstalledPackView) {
  const liveIds = pack.agent_details !== undefined ? pack.agent_details.map((a) => a.id) : pack.agents
  draft.setEditingPack(pack)
  draft.setPackJson(pack.pack ? JSON.stringify(pack.pack, null, 2) : '')
  draft.setSelectedCredId(pack.credential_id ? String(pack.credential_id) : '')
  draft.setAgentIdsInput(liveIds.join(', '))
  draft.setWorkflows(pack.workflows === true)
  draft.setStatusMsg(null)
  draft.setShowEditor(true)
}

function useConnectorEditorActions(draft: DraftState, withBusy: BusyRunner, refresh: () => Promise<void>, installedNames: ReadonlySet<string>) {
  const draftGen = useRef(0)

  const openAddForm = (initialTitle?: string) => {
    if (draft.showEditor && draft.editingPack === null) return
    const prefill = typeof initialTitle === 'string' && initialTitle.trim() ? initialTitle.trim() : ''
    draftGen.current += 1
    draft.resetDraft()
    if (prefill) draft.setPackJson(scaffoldPackJson(prefill, installedNames))
    draft.setStatusMsg(null)
    draft.setShowEditor(true)
  }

  const startEdit = (pack: InstalledPackView) => { draftGen.current += 1; applyEditDraft(draft, pack) }
  const cancelEditor = () => { draftGen.current += 1; draft.resetDraft(); draft.setShowEditor(false) }

  const loadStarter = (starter: StarterPackView) => {
    draftGen.current += 1
    draft.resetDraft()
    draft.setPackJson(JSON.stringify(starter.pack, null, 2))
    draft.setShowEditor(true)
    draft.setStatusMsg(`Loaded starter pack "${starter.title}" (${starter.schema}).`)
  }

  const handleInstall = () => withBusy(async () => {
    const startedGen = draftGen.current
    draft.setStatusMsg(null)
    try {
      const outcome = await submitPackInstall(
        draft.packJson, draft.selectedCredId, draft.agentIdsInput, draft.workflows, draft.editingPack?.name ?? null,
      )
      if (outcome.ok) {
        if (draftGen.current === startedGen) {
          draft.resetDraft()
          draft.setShowEditor(false)
        }
        await refresh()
      }
      draft.setStatusMsg(outcome.message)
    } catch (err: unknown) { draft.setStatusMsg(err instanceof Error ? err.message : 'Failed to install pack') }
  })

  return { openAddForm, startEdit, cancelEditor, loadStarter, handleInstall }
}

function useConnectorPackActions(draft: DraftState, withBusy: BusyRunner, refresh: () => Promise<void>) {
  const handleAttachCredential = (packName: string, credentialId: number): Promise<boolean> => withBusy(async () => {
    draft.setStatusMsg(null)
    try {
      await apiClient.patch(`/api/partner-packs/${encodeURIComponent(packName)}/credential`, {
        credential_id: credentialId,
      })
      draft.setStatusMsg(`Updated connection for "${packName}".`)
      await refresh()
      return true
    } catch (err: unknown) {
      draft.setStatusMsg(err instanceof Error ? err.message : `Failed to update connection for "${packName}"`)
      return false
    }
  })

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

  return { handleAttachCredential, handleRemove, handleDryRun }
}

export function useCustomConnectors(enabled?: boolean | null) {
  const [available, setAvailable] = useState<boolean | null>(enabled === false ? false : null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [packs, setPacks] = useState<InstalledPackView[]>([])
  const [connections, setConnections] = useState<ConnectorConnectionView[]>([])
  const [starters, setStarters] = useState<StarterPackView[]>([])
  const [agents, setAgents] = useState<McpWorkspaceAgent[]>([])
  const [busy, setBusy] = useState(false)
  const draft = useConnectorDraftState()
  const withBusy = useBusyRunner(setBusy)

  const refresh = useCallback(async () => {
    if (enabled === null) return
    if (enabled === false) { setLoadError(null); setAvailable(false); return }
    const bundle = await fetchConnectorBundle(enabled === true)
    if (bundle.kind === 'hidden') { setLoadError(null); setAvailable(false); return }
    if (bundle.kind === 'error') { setLoadError(LOAD_FAILED_LINE); setAvailable(true); return }
    setPacks(bundle.packs); setConnections(bundle.connections); setStarters(bundle.starters)
    setAgents(bundle.agents); setLoadError(null); setAvailable(true)
  }, [enabled])

  useEffect(() => { void refresh() }, [refresh])
  const { testingCredId, handleTestConnection } = useConnectionTester(refresh, draft.setStatusMsg)
  const installedNames = new Set(packs.map((p) => p.name.toLowerCase()))
  const editorActions = useConnectorEditorActions(draft, withBusy, refresh, installedNames)
  const packActions = useConnectorPackActions(draft, withBusy, refresh)

  return {
    available, loadError, packs, connections, starters, agents, busy, testingCredId,
    handleTestConnection, refresh, ...editorActions, ...packActions, ...draft,
  }
}

export type CustomConnectorsState = ReturnType<typeof useCustomConnectors>
