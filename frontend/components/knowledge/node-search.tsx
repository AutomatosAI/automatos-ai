'use client'

/**
 * The large-graph explorer's node search. The server is asked once the typing pauses, and an answer shows only beside
 * the words it was asked with, so a slow one cannot replace a newer one or come back after the box was cleared.
 */
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Crosshair, Loader2 } from 'lucide-react'

import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { apiClient } from '@/lib/api-client'

export const NODE_SEARCH_DELAY_MS = 300

export interface ExplorerNode {
  id: string
  label: string
  file_type?: string
  community?: number
  source_file?: string
  confidence?: number
}

export interface NodeSearch {
  readonly typed: string
  readonly setTyped: (typed: string) => void
  /** Words are in the box, so the matches take the place of the clusters. */
  readonly searching: boolean
  /** The nodes the words in the box found; undefined until they are answered. */
  readonly matches: readonly ExplorerNode[] | undefined
  readonly failed: boolean
}

export function useNodeSearch(workspaceId: string | null | undefined): NodeSearch {
  const [typed, setTyped] = useState('')
  const words = typed.trim()
  const term = useDebouncedValue(words, NODE_SEARCH_DELAY_MS)
  const answer = useQuery({
    queryKey: ['kg-node-search', workspaceId, term],
    queryFn: async () => {
      const found = (await apiClient.graphSearchNodes(term)) as { matches?: ExplorerNode[] } | null
      return found?.matches ?? []
    },
    enabled: term !== '',
    staleTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  })
  const answered = term === words
  return {
    typed,
    setTyped,
    searching: words !== '',
    matches: answered ? answer.data : undefined,
    failed: answered && answer.isError,
  }
}

interface NodeMatchesProps {
  readonly search: NodeSearch
  readonly onPick: (node: ExplorerNode) => void
}

export function NodeMatches({ search, onPick }: NodeMatchesProps) {
  const { matches, failed } = search
  return (
    <div className="space-y-1">
      <div className="text-[10px] text-muted-foreground/70 uppercase tracking-wider">Matches</div>
      {failed && <div className="text-xs text-destructive px-1">The search failed. Try again.</div>}
      {!failed && !matches && (
        <div className="flex items-center gap-2 text-xs text-muted-foreground px-1">
          <Loader2 className="w-3.5 h-3.5 animate-spin" /> Searching…
        </div>
      )}
      {matches?.length === 0 && <div className="text-xs text-muted-foreground/60 px-1">No matches</div>}
      {matches?.map((node) => (
        <button key={node.id} type="button" onClick={() => onPick(node)} className="w-full text-left text-xs px-2 py-1.5 rounded text-muted-foreground hover:bg-white/5 flex items-center gap-1.5">
          <Crosshair className="w-3 h-3 shrink-0" />
          <span className="truncate">{node.label}</span>
        </button>
      ))}
    </div>
  )
}
