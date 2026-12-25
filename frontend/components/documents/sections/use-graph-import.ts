'use client'

import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import type { ApiHttpError } from '@/lib/api-client'

import { GRAPH_IMPORTED, GRAPH_IMPORT_FAILED } from './copy'

/** What the Knowledge Graph section reads (components/knowledge/BusinessGraphPanel.tsx). */
const GRAPH_QUERIES = ['business-graph']

/** The import's answer: how large the graph is now, when the server counted it. */
type ImportedGraph = { meta?: { node_count?: number; edge_count?: number } } | null

/** Why the server refused the file ("File too large (max 50MB)"), in its own words; ours when it gave none. */
function refusalOf(err: unknown): string {
  const body = (err as ApiHttpError | null)?.body as { detail?: unknown } | null | undefined
  const detail = body?.detail
  return typeof detail === 'string' && detail !== '' ? detail : GRAPH_IMPORT_FAILED
}

/** What the graph holds after the import; just that it is done when the answer has no counts. */
function doneWords(answer: ImportedGraph): string {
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

  const send = async (file: File, merge: boolean): Promise<ImportedGraph> => {
    try {
      const { default: apiClient } = await import('@/lib/api-client')
      return (await apiClient.importBusinessGraph(file, merge)) as ImportedGraph
    } catch (err) {
      toast.error(refusalOf(err))
      throw err
    }
  }

  const importGraph = async (file: File, merge: boolean): Promise<void> => {
    setImporting(true)
    try {
      toast.success(doneWords(await send(file, merge)))
      await queryClient.invalidateQueries({ queryKey: GRAPH_QUERIES })
    } finally {
      setImporting(false)
    }
  }

  return { importing, importGraph }
}
