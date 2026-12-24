'use client'

import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { GRAPH_IMPORTED, GRAPH_IMPORT_FAILED } from './copy'

/** What the Knowledge Graph section reads (components/knowledge/BusinessGraphPanel.tsx). */
const GRAPH_QUERIES = ['business-graph']

/** Why the server refused the file ("File too large (max 50MB)"), in its own words; ours when it gave none. */
async function refusalOf(res: Response): Promise<string> {
  const answer: unknown = await res.json().catch(() => null)
  const detail = answer !== null && typeof answer === 'object' ? (answer as { detail?: unknown }).detail : null
  return typeof detail === 'string' && detail !== '' ? detail : GRAPH_IMPORT_FAILED
}

/** What the graph holds after the import, from the server's answer; just that it is done when the answer has no counts. */
async function doneWords(res: Response): Promise<string> {
  const answer = (await res.json().catch(() => null)) as { meta?: { node_count?: number; edge_count?: number } } | null
  const { node_count: nodes, edge_count: edges } = answer?.meta ?? {}
  if (nodes === undefined || edges === undefined) return GRAPH_IMPORTED
  return `${GRAPH_IMPORTED}. The Knowledge Graph now has ${nodes.toLocaleString()} nodes and ${edges.toLocaleString()} connections.`
}

/**
 * Import graph in the Knowledge Base head: sends a `.json` graph to the Knowledge Graph import, in place of the graph
 * there or added to it, says how large it is now and reads the graph on screen again. `importGraph` rejects when it
 * failed, after showing the person the server's reason, which keeps the question open to try again.
 */
export function useGraphImport() {
  const [importing, setImporting] = useState(false)
  const queryClient = useQueryClient()

  const send = async (file: File, merge: boolean): Promise<Response> => {
    try {
      const { default: apiClient } = await import('@/lib/api-client')
      const formData = new FormData()
      formData.append('file', file)
      formData.append('merge', String(merge))
      const headers: Record<string, string> = { ...(await apiClient.getAuthHeaders()) }
      const wsId = localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (wsId) headers['X-Workspace-ID'] = wsId
      return await fetch(`${apiClient.getBaseUrl()}/api/knowledge/graph/import`, {
        method: 'POST',
        headers,
        body: formData,
      })
    } catch (err) {
      toast.error(GRAPH_IMPORT_FAILED)
      throw err
    }
  }

  const importGraph = async (file: File, merge: boolean): Promise<void> => {
    setImporting(true)
    try {
      const res = await send(file, merge)
      if (!res.ok) {
        const refusal = await refusalOf(res)
        toast.error(refusal)
        throw new Error(`Graph import refused (${res.status}): ${refusal}`)
      }
      toast.success(await doneWords(res))
      await queryClient.invalidateQueries({ queryKey: GRAPH_QUERIES })
    } finally {
      setImporting(false)
    }
  }

  return { importing, importGraph }
}
