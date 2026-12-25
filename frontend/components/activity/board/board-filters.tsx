'use client'

import { useEffect, useRef, useState } from 'react'
import { Search, Filter, Bot } from 'lucide-react'
import { Input } from '@/components/ui/input'
import { PremiumIcon } from '@/components/shared'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { useAssignableAgents } from '@/hooks/use-agent-api'
import type { BoardFilters } from '@/hooks/use-board-tasks'
import { cn } from '@/lib/utils'
import { FROM_SUGGESTIONS_LABEL } from './from-suggestions'

/** How long the typing stops before the board is searched. */
export const SEARCH_DELAY_MS = 300

/** "From suggestions", on or off; pressed, it keeps only the tickets a suggestion's Start filed. */
export function FromSuggestionsToggle({ on, onChange }: { readonly on: boolean; readonly onChange: (on: boolean) => void }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={() => onChange(!on)}
      className={cn(
        'h-8 rounded-md border px-2.5 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
        on ? 'border-foreground/40 bg-secondary text-foreground' : 'border-input bg-secondary/30 text-muted-foreground hover:text-foreground',
      )}
    >
      {FROM_SUGGESTIONS_LABEL}
    </button>
  )
}

interface BoardFiltersBarProps {
  filters: BoardFilters
  onFiltersChange: (filters: BoardFilters) => void
  selectedAgentId: number | null
  onSelectAgent: (agentId: number | null) => void
  agentCount: number
  taskCount: number
  className?: string
}

export function BoardFiltersBar({
  filters,
  onFiltersChange,
  selectedAgentId,
  onSelectAgent,
  agentCount,
  taskCount,
  className,
}: BoardFiltersBarProps) {
  const [searchValue, setSearchValue] = useState(filters.search ?? '')
  const { data: rawAgents } = useAssignableAgents()
  const agents = (rawAgents as any[]) ?? []

  // The search is applied to the filters as they are when the typing stops, not as they were at the last key.
  const latest = useRef({ filters, onFiltersChange })
  latest.current = { filters, onFiltersChange }
  const searchTimer = useRef<ReturnType<typeof setTimeout>>()
  useEffect(() => () => clearTimeout(searchTimer.current), [])

  const handleSearch = (value: string) => {
    setSearchValue(value)
    clearTimeout(searchTimer.current)
    searchTimer.current = setTimeout(() => {
      latest.current.onFiltersChange({ ...latest.current.filters, search: value || null })
    }, SEARCH_DELAY_MS)
  }

  return (
    <div className={cn('flex items-center justify-between gap-3 flex-wrap', className)}>
      <div className="flex items-center gap-2 flex-wrap">
        {/* Priority filter */}
        <Select
          value={filters.priority ?? 'all'}
          onValueChange={(v) => onFiltersChange({ ...filters, priority: v === 'all' ? null : v })}
        >
          <SelectTrigger aria-label="Filter by priority" className="w-32 h-8 text-xs bg-secondary/30">
            <SelectValue placeholder="Priority" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All Priorities</SelectItem>
            <SelectItem value="urgent">Urgent</SelectItem>
            <SelectItem value="high">High</SelectItem>
            <SelectItem value="medium">Medium</SelectItem>
            <SelectItem value="low">Low</SelectItem>
          </SelectContent>
        </Select>

        {/* Type filter */}
        <Select
          value={filters.type ?? 'all'}
          onValueChange={(v) => onFiltersChange({ ...filters, type: v === 'all' ? null : v })}
        >
          <SelectTrigger aria-label="Filter by type" className="w-28 h-8 text-xs bg-secondary/30">
            <SelectValue placeholder="Type" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All Types</SelectItem>
            <SelectItem value="mission">Mission</SelectItem>
            <SelectItem value="playbook">Playbook</SelectItem>
            <SelectItem value="task">Ticket</SelectItem>
          </SelectContent>
        </Select>

        <FromSuggestionsToggle
          on={Boolean(filters.from_suggestions)}
          onChange={(on) => onFiltersChange({ ...filters, from_suggestions: on })}
        />

        {/* Agent filter */}
        <Select
          value={selectedAgentId?.toString() ?? 'all'}
          onValueChange={(v) => onSelectAgent(v === 'all' ? null : Number(v))}
        >
          <SelectTrigger aria-label="Filter by agent" className="w-40 h-8 text-xs bg-secondary/30">
            <div className="flex items-center gap-1.5">
              <Bot className="w-3 h-3 text-muted-foreground shrink-0" aria-hidden="true" />
              <SelectValue placeholder="Agent" />
            </div>
          </SelectTrigger>
          <SelectContent className="max-h-64">
            <SelectItem value="all">All Agents</SelectItem>
            {agents.map((agent: any) => (
              <SelectItem key={agent.id} value={agent.id.toString()}>
                <div className="flex items-center gap-1.5">
                  {agent.premium_icon ? (
                    <PremiumIcon name={agent.premium_icon} size={14} />
                  ) : (
                    <Bot className="w-3.5 h-3.5 text-primary" />
                  )}
                  <span className="truncate">{agent.name}</span>
                </div>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>

        {/* Search */}
        <div className="relative">
          <Search className="pointer-events-none z-10 absolute left-2 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
          <Input
            value={searchValue}
            onChange={(e) => handleSearch(e.target.value)}
            placeholder="Search tickets..."
            className="h-8 text-xs pl-7 w-48 bg-secondary/30"
          />
        </div>
      </div>

      {/* Stats */}
      <div className="flex items-center gap-4 text-xs text-muted-foreground">
        <span>
          <strong className="text-foreground">{agentCount}</strong> agents active
        </span>
        <span>
          <strong className="text-foreground">{taskCount}</strong> tickets in queue
        </span>
      </div>
    </div>
  )
}
