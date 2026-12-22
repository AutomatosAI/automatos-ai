'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { useIsFetching, useQueryClient } from '@tanstack/react-query'
import { Plus, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { PageHeader, SearchInput } from '@/components/shared'
import { ViewToggle } from '@/components/shared/view-toggle'
import { PlaybooksTab } from '@/components/workflows/playbooks-tab'
import { playbookKeys } from '@/hooks/use-playbook-api'
import { useViewMode } from '@/hooks/use-view-mode'

export function PlaybooksPanel() {
  const router = useRouter()
  const queryClient = useQueryClient()
  const isFetching = useIsFetching({ queryKey: playbookKeys.lists() }) > 0
  const [searchQuery, setSearchQuery] = useState('')
  const [viewMode, setViewMode] = useViewMode('playbooks')
  const [createOpen, setCreateOpen] = useState(false)

  const handleRefresh = () => {
    void queryClient.invalidateQueries({ queryKey: playbookKeys.lists() })
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Playbooks"
        titleAccent=""
        eyebrow="Assignments · reusable steps"
        lede="Multi-step automations you can run on demand. Pick a playbook, fill in the inputs, and the same sequence of agents runs every time."
        actions={
          <>
            <Button
              type="button"
              onClick={handleRefresh}
              variant="outline"
              disabled={isFetching}
            >
              <RefreshCw className={`w-4 h-4 mr-1.5 ${isFetching ? 'animate-spin' : ''}`} />
              {isFetching ? 'Refreshing…' : 'Refresh'}
            </Button>
            <Button type="button" onClick={() => setCreateOpen(true)}>
              <Plus className="w-4 h-4 mr-1.5" />
              New Playbook
            </Button>
          </>
        }
      />

      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
        <SearchInput
          value={searchQuery}
          onChange={setSearchQuery}
          placeholder="Search playbooks..."
          ariaLabel="Search playbooks"
          className="w-full sm:max-w-sm"
        />
        <ViewToggle
          value={viewMode}
          onChange={setViewMode}
          className="self-start sm:self-auto"
        />
      </div>

      <PlaybooksTab
        searchTerm={searchQuery.trim() || undefined}
        viewMode={viewMode}
        externalCreateOpen={createOpen}
        onCreateModalClosed={() => setCreateOpen(false)}
        onUseRecipe={() => {}}
        onExecuteRecipe={(_workflowId, info) => {
          if (info?.recipeExecutionId) {
            const id = encodeURIComponent(info.recipeExecutionId)
            const recipeId = encodeURIComponent(info.recipeId || '')
            router.push(`/activity/execution?id=${id}&recipeId=${recipeId}` as any)
          }
        }}
      />
    </div>
  )
}
