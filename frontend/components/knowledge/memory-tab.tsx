'use client'

import { useState, useCallback, useMemo } from 'react'
import { ArrowLeft } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import {
  useMemoryBrowse,
  useConsolidateMemories,
} from '@/hooks/use-memory-explorer-api'
import type { MemoryFilters } from '@/hooks/use-memory-explorer-api'
import { HealthBanner, MemorySidebar, MemoryViewer } from '@/components/activity/memory'
import { useMemoryDelete } from './use-memory-delete'

type MemoryFilterKey =
  | 'all'
  | 'transcript'
  | 'mission_summary'
  | 'task_failure'
  | 'retry_recovery'
  | 'facts'

export interface MemoryTabProps {
  /** The search the page opens with: what ⌘K found a memory by (lib/documents/memory-link.ts). */
  readonly initialQuery?: string
  /** Hears each search made here, '' once it is cleared, so the page's address can hold it. */
  readonly onSearched?: (query: string) => void
}

export function MemoryTab({ initialQuery = '', onSearched }: MemoryTabProps) {
  const [filters, setFilters] = useState<MemoryFilters>({ limit: 50, query: initialQuery || undefined })
  const [activeFilter, setActiveFilter] = useState<MemoryFilterKey>('all')
  const [searchInput, setSearchInput] = useState(initialQuery)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [showConsolidate, setShowConsolidate] = useState(false)
  const [mobileShowViewer, setMobileShowViewer] = useState(false)

  const { data, isLoading } = useMemoryBrowse(filters)
  const consolidate = useConsolidateMemories()

  const memories = data?.memories ?? []
  const total = data?.total ?? 0
  const activeMemory = useMemo(
    () => memories.find((m) => m.id === selectedId) ?? null,
    [memories, selectedId]
  )

  const searchBy = useCallback((text: string) => {
    const query = text.trim()
    setFilters((prev) => ({ ...prev, query: query || undefined }))
    onSearched?.(query)
  }, [onSearched])

  const handleSearch = useCallback(() => searchBy(searchInput), [searchBy, searchInput])

  const handleClearSearch = useCallback(() => {
    setSearchInput('')
    searchBy('')
  }, [searchBy])

  const handleSelectMemory = useCallback((id: string) => {
    setSelectedId(id)
    setMobileShowViewer(true)
  }, [])

  const handleToggleSelect = useCallback((id: string, checked: boolean) => {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (checked) next.add(id)
      else next.delete(id)
      return next
    })
  }, [])

  const handleDeleted = useCallback((gone: readonly string[]) => {
    setSelectedIds((prev) => new Set(Array.from(prev).filter((id) => !gone.includes(id))))
    setSelectedId((prev) => (prev !== null && gone.includes(prev) ? null : prev))
  }, [])
  const deleting = useMemoryDelete(handleDeleted)

  const handleConsolidate = useCallback(
    (strategy: 'merge' | 'summarise') => {
      consolidate.mutate({ memory_ids: Array.from(selectedIds), strategy })
      setSelectedIds(new Set())
      setShowConsolidate(false)
    },
    [selectedIds, consolidate]
  )

  const handleFilterChange = useCallback((next: MemoryFilterKey) => {
    setActiveFilter(next)
    setSelectedId(null)
    setFilters((prev) => {
      const { content_type, tier, ...rest } = prev
      switch (next) {
        case 'all':
          return { ...rest }
        case 'facts':
          return { ...rest, tier: 'l3' }
        default:
          return { ...rest, tier: 'l2', content_type: next }
      }
    })
  }, [])

  return (
    <div className="space-y-4">
      <HealthBanner />

      <div className="glass-card overflow-hidden" style={{ height: 'calc(100vh - 260px)', minHeight: 480 }}>
        <div className="flex h-full">
          <div className={cn(
            'w-full lg:w-[340px] lg:min-w-[280px] border-r border-border/40 flex-shrink-0',
            mobileShowViewer ? 'hidden lg:flex lg:flex-col' : 'flex flex-col'
          )}>
            <MemorySidebar
              memories={memories}
              selectedId={selectedId}
              onSelect={handleSelectMemory}
              searchInput={searchInput}
              onSearchChange={setSearchInput}
              onSearchSubmit={handleSearch}
              onClearSearch={handleClearSearch}
              hasActiveQuery={!!filters.query}
              total={total}
              isLoading={isLoading}
              activeFilter={activeFilter}
              onFilterChange={handleFilterChange}
            />
          </div>

          <div className={cn(
            'flex-1 flex flex-col min-w-0',
            mobileShowViewer ? 'flex' : 'hidden lg:flex'
          )}>
            {mobileShowViewer && (
              <div className="lg:hidden px-3 py-2 border-b border-border/40">
                <Button variant="ghost" size="sm" className="h-7 text-xs gap-1" onClick={() => setMobileShowViewer(false)}>
                  <ArrowLeft className="w-3.5 h-3.5" />
                  Back to list
                </Button>
              </div>
            )}
            <MemoryViewer
              memory={activeMemory}
              isSelected={selectedId ? selectedIds.has(selectedId) : false}
              onToggleSelect={handleToggleSelect}
              onDelete={(id) => deleting.ask([id])}
              selectedCount={selectedIds.size}
              onMerge={() => setShowConsolidate(true)}
              onBulkDelete={() => deleting.ask(Array.from(selectedIds))}
            />
          </div>
        </div>
      </div>

      {memories.length > 0 && memories.length < total && (
        <div className="text-center">
          <Button variant="outline" size="sm" onClick={() => setFilters((prev) => ({ ...prev, limit: (prev.limit || 50) + 50 }))}>
            Load More ({total - memories.length} remaining)
          </Button>
        </div>
      )}

      {deleting.question}

      <AlertDialog open={showConsolidate} onOpenChange={setShowConsolidate}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Consolidate {selectedIds.size} Memories</AlertDialogTitle>
            <AlertDialogDescription>Choose how to combine these memories into a single entry.</AlertDialogDescription>
          </AlertDialogHeader>
          <div className="grid grid-cols-2 gap-3 py-4">
            <button onClick={() => handleConsolidate('merge')} className="glass-card p-4 text-left hover:bg-secondary/40 transition-colors">
              <p className="font-medium text-sm">Merge</p>
              <p className="text-xs text-muted-foreground mt-1">Combine content into one memory, keeping the latest metadata.</p>
            </button>
            <button onClick={() => handleConsolidate('summarise')} className="glass-card p-4 text-left hover:bg-secondary/40 transition-colors">
              <p className="font-medium text-sm">Summarise</p>
              <p className="text-xs text-muted-foreground mt-1">AI generates a concise summary replacing all selected memories.</p>
            </button>
          </div>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
