'use client'

import { Eye, Filter } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useDocumentTeamCounts, useTeams } from '@/hooks/use-teams'

interface DocumentsTeamFilterProps {
  /** The team the documents are filtered to, or null for all teams. */
  readonly teamFilter: string | null
  readonly onTeamFilterChange: (team: string | null) => void
}

/** "Sales (40 of its own)": the documents tagged for the team, a part of what it sees, since it sees the public ones too. */
function teamLabel(name: string, own: number | undefined): string {
  return own === undefined ? name : `${name} (${own.toLocaleString()} of its own)`
}

/**
 * PRD-158 S3: the team filter that scopes the DOCUMENTS (it feeds useDocuments), with each team's count and the
 * agent-eye view. Classic draws it above the sections, Studio inside the Documents section (PRD-244). The number cards
 * that sat above it are gone (PRD-291 §4.11, D1); the Processing tab carries the count of unfinished documents.
 */
export function DocumentsTeamFilter({ teamFilter, onTeamFilterChange }: DocumentsTeamFilterProps) {
  const { data: teams = [] } = useTeams()
  const { data: teamCounts } = useDocumentTeamCounts()

  return (
    <div className="flex flex-wrap items-center gap-3">
      <div className="flex items-center gap-2">
        <Filter className="w-4 h-4 text-muted-foreground" aria-hidden="true" />
        <Select
          value={teamFilter ?? 'all'}
          onValueChange={(v) => onTeamFilterChange(v === 'all' ? null : v)}
        >
          <SelectTrigger aria-label="Filter documents by team" className="w-[240px]">
            <SelectValue placeholder="All teams" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">
              {teamCounts === undefined ? 'All teams' : `All teams (${teamCounts.total.toLocaleString()})`}
            </SelectItem>
            {teams.map((t) => (
              <SelectItem key={t.id} value={t.normalized_name}>
                {teamLabel(t.name, teamCounts === undefined ? undefined : teamCounts.counts[t.normalized_name] ?? 0)}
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
  )
}
