'use client'

import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { useBulkUpdateTeamAccess } from '@/hooks/use-teams'

import { TeamMultiSelect } from '../team-multi-select'

interface BulkTeamBarProps {
  readonly selectedIds: ReadonlySet<number>
  /** Unselects every document: after the teams are set, or by the person. */
  readonly onClear: () => void
}

/** PRD-158 S4: sets the teams of the selected documents. Drawn only while something is selected. */
export function BulkTeamBar({ selectedIds, onClear }: BulkTeamBarProps) {
  const [teams, setTeams] = useState<string[]>([])
  const update = useBulkUpdateTeamAccess()

  const apply = async () => {
    try {
      await update.mutateAsync({ ids: Array.from(selectedIds), teamAccess: teams })
    } catch {
      // The hook tells the person; the selection stays, to try again.
      return
    }
    setTeams([])
    onClear()
  }

  if (selectedIds.size === 0) return null
  return (
    <div className="flex flex-wrap items-end gap-3 p-3 rounded-lg border border-border bg-secondary/30">
      <div className="flex-1 min-w-[220px]">
        <p className="text-xs text-muted-foreground mb-1">
          Set teams for {selectedIds.size} selected document{selectedIds.size > 1 ? 's' : ''} (empty = visible to all)
        </p>
        <TeamMultiSelect value={teams} onChange={setTeams} />
      </div>
      <Button size="sm" disabled={update.isLoading} onClick={() => void apply()}>
        {update.isLoading ? 'Applying…' : 'Apply teams'}
      </Button>
      <Button size="sm" variant="ghost" onClick={onClear}>
        Clear
      </Button>
    </div>
  )
}
