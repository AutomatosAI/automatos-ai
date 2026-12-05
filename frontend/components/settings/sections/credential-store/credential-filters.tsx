'use client'

/** PRD-293 US-407 — the list's search box and environment filter (both kept from today's tab). */
import { Input } from '@/components/ui/input'
import { FOCUS_RING } from '@/components/settings/parts/chips'
import { cn } from '@/lib/utils'

import { ALL_ENVIRONMENTS, ENVIRONMENTS, ENVIRONMENT_LABEL, SEARCH_LABEL, SEARCH_PLACEHOLDER } from './copy'

export const SELECT_CLASS = cn(
  'h-9 rounded-md border border-input bg-background px-3 text-sm text-foreground disabled:cursor-not-allowed disabled:opacity-60',
  FOCUS_RING,
)

export interface CredentialFiltersProps {
  readonly search: string
  readonly environment: string
  readonly onSearch: (value: string) => void
  readonly onEnvironment: (value: string) => void
}

export function CredentialFilters({ search, environment, onSearch, onEnvironment }: CredentialFiltersProps) {
  return (
    <div className="flex flex-wrap gap-3 py-3" data-testid="credential-filters">
      <Input
        type="search" aria-label={SEARCH_LABEL} placeholder={SEARCH_PLACEHOLDER} value={search}
        onChange={(event) => onSearch(event.target.value)} className="min-w-[12rem] flex-1"
      />
      <select aria-label={ENVIRONMENT_LABEL} value={environment} onChange={(event) => onEnvironment(event.target.value)} className={SELECT_CLASS}>
        <option value="">{ALL_ENVIRONMENTS}</option>
        {ENVIRONMENTS.map((env) => <option key={env.value} value={env.value}>{env.label}</option>)}
      </select>
    </div>
  )
}
