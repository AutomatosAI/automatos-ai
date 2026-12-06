'use client'

import { useCallback, useEffect, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import type { McpServerView } from './mcp-connector-types'

export function useMcpConnectors() {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [servers, setServers] = useState<McpServerView[]>([])
  const [showForm, setShowForm] = useState(false)
  const [slug, setSlug] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [endpointUrl, setEndpointUrl] = useState('')
  const [allowToolsInput, setAllowToolsInput] = useState('')
  const [agentsInput, setAgentsInput] = useState('')
  const [trustHints, setTrustHints] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const res = await apiClient.get<{ servers: McpServerView[] }>('/api/mcp-connectors')
      setServers(res?.servers ?? [])
      setAvailable(true)
    } catch {
      setAvailable(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const handleSave = async () => {
    setStatusMsg(null)
    const name = slug.trim().toLowerCase()
    if (!name || !endpointUrl.trim().startsWith('https://')) {
      setStatusMsg('Provide a lowercase slug and an https:// endpoint URL.')
      return
    }
    const existing = servers.find((s) => s.name === name)
    const allow_tools = allowToolsInput.split(',').map((s) => s.trim()).filter(Boolean)
    const agents = agentsInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n > 0)

    setBusy(true)
    try {
      await apiClient.put(`/api/mcp-connectors/${encodeURIComponent(name)}`, {
        display_name: displayName.trim() || name,
        endpoint_url: endpointUrl.trim(),
        credential_id: existing?.credential_id ?? null,
        allow_tools,
        max_tools: existing?.max_tools ?? 30,
        trust_read_only_hints: trustHints,
        agents,
      })
      setShowForm(false)
      setSlug('')
      setDisplayName('')
      setEndpointUrl('')
      setAllowToolsInput('')
      setAgentsInput('')
      setTrustHints(false)
      setStatusMsg(`Registered MCP server "${name}".`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to save MCP server')
    } finally {
      setBusy(false)
    }
  }

  const handleRefreshTools = async (name: string) => {
    setBusy(true)
    setStatusMsg(null)
    try {
      const res = await apiClient.post<McpServerView>(`/api/mcp-connectors/${encodeURIComponent(name)}/refresh`, {})
      setStatusMsg(`Refreshed "${name}": ${res?.discovered_tool_count ?? 0} tool(s) discovered (icons stripped).`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to refresh MCP server')
    } finally {
      setBusy(false)
    }
  }

  const handleRemove = async (name: string) => {
    setBusy(true)
    try {
      await apiClient.delete(`/api/mcp-connectors/${encodeURIComponent(name)}`)
      setStatusMsg(`Removed MCP server "${name}".`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : `Failed to remove "${name}"`)
    } finally {
      setBusy(false)
    }
  }

  return {
    available,
    servers,
    showForm,
    setShowForm,
    slug,
    setSlug,
    displayName,
    setDisplayName,
    endpointUrl,
    setEndpointUrl,
    allowToolsInput,
    setAllowToolsInput,
    agentsInput,
    setAgentsInput,
    trustHints,
    setTrustHints,
    statusMsg,
    busy,
    handleSave,
    handleRefreshTools,
    handleRemove,
  }
}
