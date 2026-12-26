'use client'

import { useCallback, useState } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'
import { isHiddenStatus, LOAD_FAILED_LINE } from './developer-parts'
import {
  formatAgentIdsError,
  parseAgentIdsInput,
  pinnedToolsOf,
  type McpServerView,
} from './mcp-connector-types'
import { useBlockReads } from './use-block-reads'
import { useFormAgents, useFormCredentials } from './use-form-lookups'

interface SaveServerInput {
  slug: string
  displayName: string
  endpointUrl: string
  credentialId: number | null
  allowToolsInput: string
  agentsInput: string
  trustHints: boolean
  readOnlyTools: readonly string[]
  servers: McpServerView[]
  /** The form was opened with a card's Edit, not to add a server. */
  editing: boolean
}

async function submitMcpServer(input: SaveServerInput): Promise<{ ok: boolean; message: string }> {
  const name = input.slug.trim().toLowerCase()
  if (!name || !input.endpointUrl.trim().startsWith('https://')) {
    return { ok: false, message: 'Provide a lowercase slug and an https:// endpoint URL.' }
  }
  const existing = input.servers.find((s) => s.name === name)
  if (existing && !input.editing) {
    return { ok: false, message: `An MCP server named "${name}" is already registered. Use Edit on it to change it.` }
  }
  const allow_tools = pinnedToolsOf(input.allowToolsInput)
  // Only pinned tools can be marked: a tick left on a tool that was since unpinned is dropped.
  const read_only_tools = input.readOnlyTools.filter((tool) => allow_tools.includes(tool))
  const { ids: agents, invalidTokens } = parseAgentIdsInput(input.agentsInput)
  if (invalidTokens.length > 0) {
    return { ok: false, message: formatAgentIdsError(invalidTokens) }
  }
  await apiClient.put(`/api/mcp-connectors/${encodeURIComponent(name)}`, {
    display_name: input.displayName.trim() || name,
    endpoint_url: input.endpointUrl.trim(),
    credential_id: input.credentialId,
    allow_tools,
    max_tools: existing?.max_tools ?? 30,
    trust_read_only_hints: input.trustHints,
    read_only_tools,
    agents,
  })
  const done = existing ? 'Saved' : 'Registered'
  return { ok: true, message: `${done} MCP server "${name}".` }
}

async function refreshMcpServerTools(name: string): Promise<string> {
  const res = await apiClient.post<McpServerView>(`/api/mcp-connectors/${encodeURIComponent(name)}/refresh`, {})
  return `Refreshed "${name}": ${res?.discovered_tool_count ?? 0} tool(s) discovered (icons stripped).`
}

async function deleteMcpServer(name: string): Promise<string> {
  await apiClient.delete(`/api/mcp-connectors/${encodeURIComponent(name)}`)
  return `Removed MCP server "${name}".`
}

function useBusyAction(setBusy: (b: boolean) => void) {
  return async (fn: () => Promise<void>) => {
    setBusy(true)
    try { await fn() } finally { setBusy(false) }
  }
}

/** The register form's fields, their setters, and `resetFields`. */
function useMcpServerFields() {
  const [slug, setSlug] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [endpointUrl, setEndpointUrl] = useState('')
  const [credentialId, setCredentialId] = useState<number | null>(null)
  const [allowToolsInput, setAllowToolsInput] = useState('')
  const [agentsInput, setAgentsInput] = useState('')
  const [trustHints, setTrustHints] = useState(false)
  const [readOnlyTools, setReadOnlyTools] = useState<string[]>([])
  const resetFields = () => {
    setSlug(''); setDisplayName(''); setEndpointUrl(''); setCredentialId(null)
    setAllowToolsInput(''); setAgentsInput(''); setTrustHints(false); setReadOnlyTools([])
  }
  /** Fill the form with a saved server's values, so a save keeps what is not changed. */
  const fillFrom = (srv: McpServerView) => {
    setSlug(srv.name); setDisplayName(srv.display_name); setEndpointUrl(srv.endpoint_url)
    setCredentialId(srv.credential_id); setAllowToolsInput(srv.allow_tools.join(', '))
    setAgentsInput(srv.agents.join(', ')); setTrustHints(srv.trust_read_only_hints)
    setReadOnlyTools([...srv.read_only_tools])
  }
  return {
    slug, setSlug, displayName, setDisplayName, endpointUrl, setEndpointUrl, credentialId, setCredentialId,
    allowToolsInput, setAllowToolsInput, agentsInput, setAgentsInput, trustHints, setTrustHints,
    readOnlyTools, setReadOnlyTools, resetFields, fillFrom,
  }
}

/** The servers, read when they are due; `closeForm` runs when the person switched to another workspace. */
function useMcpConnectorData(closeForm: () => void) {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [servers, setServers] = useState<McpServerView[]>([])

  const read = useCallback(async (isShown: () => boolean) => {
    try {
      const res = await apiClient.get<{ servers: McpServerView[] }>('/api/mcp-connectors')
      if (!isShown()) return
      setServers(res?.servers ?? [])
      setLoadError(null)
      setAvailable(true)
    } catch (err) {
      if (!isShown()) return
      const hidden = isHiddenStatus(err)
      setLoadError(hidden ? null : LOAD_FAILED_LINE)
      setAvailable(!hidden)
    }
  }, [])
  const refresh = useBlockReads(read, () => {
    setAvailable(null); setLoadError(null); setServers([])
    closeForm()
  })

  return { available, loadError, servers, refresh }
}

export function useMcpConnectors() {
  const [showForm, setShowForm] = useState(false)
  const fields = useMcpServerFields()
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [editing, setEditing] = useState<string | null>(null)
  const withBusy = useBusyAction(setBusy)

  const agents = useFormAgents(showForm)
  const { credentials } = useFormCredentials(showForm)

  const resetForm = () => { setShowForm(false); setEditing(null); fields.resetFields() }
  const { available, loadError, servers, refresh } = useMcpConnectorData(() => { resetForm(); setStatusMsg(null) })

  /** The page's Add: the form opens empty. One already open to add a server keeps what was typed. */
  const openAddForm = () => {
    if (showForm && editing === null) return
    fields.resetFields(); setEditing(null); setShowForm(true); setStatusMsg(null)
  }

  /** A card's Edit: the form opens holding that server's saved values. */
  const startEdit = (srv: McpServerView) => {
    fields.fillFrom(srv); setEditing(srv.name); setShowForm(true); setStatusMsg(null)
  }

  const runSubmitMcpServer = useStepUp(submitMcpServer)
  const runDeleteMcpServer = useStepUp(deleteMcpServer)

  const handleSave = () => withBusy(async () => {
    setStatusMsg(null)
    try {
      const res = await runSubmitMcpServer({ ...fields, servers, editing: editing !== null })
      if (res.ok) { resetForm(); await refresh() }
      setStatusMsg(res.message)
    } catch (err: unknown) { setStatusMsg(err instanceof Error ? err.message : 'Failed to save MCP server') }
  })

  const handleRefreshTools = (name: string) => withBusy(async () => {
    setStatusMsg(null)
    try { setStatusMsg(await refreshMcpServerTools(name)); await refresh() }
    catch (err: unknown) { setStatusMsg(err instanceof Error ? err.message : 'Failed to refresh MCP server') }
  })

  /** Rejects when it was refused, after saying so in a toast: the question that asked lies over the status line. */
  const handleRemove = (name: string) => withBusy(async () => {
    try { setStatusMsg(await runDeleteMcpServer(name)); await refresh() }
    catch (err: unknown) { toast.error(err instanceof Error ? err.message : `Failed to remove "${name}"`); throw err }
  })

  return {
    ...fields, available, loadError, refresh, servers, credentials, agents, showForm, openAddForm, resetForm, editing, startEdit,
    statusMsg, busy, handleSave, handleRefreshTools, handleRemove,
  }
}

export type McpConnectorsState = ReturnType<typeof useMcpConnectors>
