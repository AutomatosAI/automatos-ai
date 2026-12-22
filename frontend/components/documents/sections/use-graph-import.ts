'use client'

import { useState, type ChangeEvent, type RefObject } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { GRAPH_IMPORT_FAILED } from './copy'

const GRAPH_FILE_SUFFIX = '.json'
/** What the Knowledge Graph section reads (components/knowledge/BusinessGraphPanel.tsx). */
const GRAPH_QUERIES = ['business-graph']

/**
 * Import graph in the Knowledge Base head: sends a chosen `.json` graph to the Knowledge Graph import, then reads the
 * graph on screen again. A failure is shown to the person; its detail goes to the console.
 */
export function useGraphImport(graphFileRef: RefObject<HTMLInputElement>) {
  const [importing, setImporting] = useState(false)
  const queryClient = useQueryClient()

  const importGraph = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file || !file.name.endsWith(GRAPH_FILE_SUFFIX)) return
    if (graphFileRef.current) graphFileRef.current.value = ''
    setImporting(true)
    try {
      const { default: apiClient } = await import('@/lib/api-client')
      const formData = new FormData()
      formData.append('file', file)
      formData.append('merge', 'false')
      const headers: Record<string, string> = { ...(await apiClient.getAuthHeaders()) }
      const wsId = localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
      if (wsId) headers['X-Workspace-ID'] = wsId
      const res = await fetch(`${apiClient.getBaseUrl()}/api/knowledge/graph/import`, {
        method: 'POST',
        headers,
        body: formData,
      })
      if (!res.ok) throw new Error(await res.text())
      await queryClient.invalidateQueries({ queryKey: GRAPH_QUERIES })
    } catch (err) {
      console.error('[GraphImport]', err instanceof Error ? err.message : err)
      toast.error(GRAPH_IMPORT_FAILED)
    } finally {
      setImporting(false)
    }
  }

  return { importing, importGraph }
}
