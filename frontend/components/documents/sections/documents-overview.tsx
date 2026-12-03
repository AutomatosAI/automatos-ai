'use client'

import { useMemo } from 'react'
import { Eye, Filter } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { StatsBar } from '@/components/shared/stats-bar'
import { useDocumentTeamCounts, useTeams } from '@/hooks/use-teams'

import { documentStatCards } from './document-stats'
import type { BackendDocument } from './types'

interface DocumentsOverviewProps {
  /** The documents the page lists, under the team filter. */
  readonly documents: readonly BackendDocument[]
  /** The team the documents are filtered to, or null for all teams. */
  readonly teamFilter: string | null
  readonly onTeamFilterChange: (team: string | null) => void
}

/**
 * The number cards and the team filter that describe the DOCUMENTS (the filter feeds useDocuments). Classic draws
 * them above the sections, Studio inside the Documents section (PRD-244). Moved unchanged from document-management.tsx.
 */
export function DocumentsOverview({ documents, teamFilter, onTeamFilterChange }: DocumentsOverviewProps) {
  const { data: teams = [] } = useTeams()
  const { data: teamCounts } = useDocumentTeamCounts()
  const stats = useMemo(() => documentStatCards(documents), [documents])

  return (
    <>
      {/* Stats Overview */}
      <StatsBar stats={stats} />

      {/* PRD-158 S3: page-level team filter + per-team counts + agent-eye-view */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2">
          <Filter className="w-4 h-4 text-muted-foreground" />
          <Select
            value={teamFilter ?? 'all'}
            onValueChange={(v) => onTeamFilterChange(v === 'all' ? null : v)}
          >
            <SelectTrigger className="w-[240px]">
              <SelectValue placeholder="All teams" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">
                All teams ({teamCounts?.total ?? documents.length})
              </SelectItem>
              {teams.map((t) => (
                <SelectItem key={t.id} value={t.normalized_name}>
                  {t.name} ({teamCounts?.counts?.[t.normalized_name] ?? 0})
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        {teamFilter && (
          <Badge variant="secondary" className="gap-1.5">
            <Eye className="w-3 h-3" />
            Agent-eye view: “{teams.find((t) => t.normalized_name === teamFilter)?.name ?? teamFilter}”
            sees public + its own documents
          </Badge>
        )}
      </div>
    </>
  )
}
