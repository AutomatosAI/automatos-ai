'use client'

/**
 * PRD-315 8.2 — Settings in ⌘K: the sections the person has, and the settings in them, found as "Search settings"
 * finds them (components/settings/shell/settings-search.ts), from the same list of sections. Nothing while it is
 * not yet known what the person has.
 *
 * Drawn only while the dialog is open with something typed, so the reads that say what the person has
 * (use-settings-person.ts) are made only then.
 */
import { useMemo } from 'react'
import { SlidersHorizontal } from 'lucide-react'

import { searchSettings, settingsSearchEntries, type SettingsSearchHit } from '@/components/settings/shell/settings-search'
import { useSettingsPerson } from '@/components/settings/shell/use-settings-person'
import { CommandGroup, CommandItem } from '@/components/ui/command'
import { settingsGroupsFor } from '@/lib/settings/sections'

const SETTINGS_HEADING = 'Settings'
/** Settings listed per search, after the sections, as the other sources ask for `limit=5`. */
const SETTINGS_SHOWN = 5

function useSettingsHits(query: string): readonly SettingsSearchHit[] {
  const person = useSettingsPerson()
  const entries = useMemo(() => (person === null ? [] : settingsSearchEntries(settingsGroupsFor(person))), [person])
  return useMemo(() => {
    const { section, setting } = searchSettings(entries, query).byKind
    return [...section, ...setting.slice(0, SETTINGS_SHOWN)]
  }, [entries, query])
}

export interface SettingsResultsProps {
  readonly query: string
  readonly onSelect: (href: string) => void
}

export function SettingsResults({ query, onSelect }: SettingsResultsProps) {
  const hits = useSettingsHits(query)
  if (hits.length === 0) return null
  return (
    <CommandGroup heading={SETTINGS_HEADING}>
      {hits.map(({ entry }) => (
        // cmdk filters by value too: with the query in it, a section found by another word ("theme") stays listed.
        <CommandItem key={`${entry.href} ${entry.label}`} value={`settings-${entry.label} ${entry.where} ${query}`} onSelect={() => onSelect(entry.href)}>
          <SlidersHorizontal className="mr-2 h-4 w-4 shrink-0 opacity-70" aria-hidden="true" />
          <div className="flex flex-col gap-0.5 overflow-hidden">
            <span className="truncate">{entry.label}</span>
            <span className="truncate text-xs text-muted-foreground">{entry.where}</span>
          </div>
        </CommandItem>
      ))}
    </CommandGroup>
  )
}
