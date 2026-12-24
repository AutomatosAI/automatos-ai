'use client'

import { useMemo } from 'react'
import { useRouter } from 'next/navigation'
import { LayoutDashboard, ListTodo, Bot, Brain, Share2, Palette } from 'lucide-react'
import {
  CommandDialog,
  CommandInput,
  CommandList,
  CommandGroup,
  CommandItem,
  CommandEmpty,
  CommandSeparator,
} from '@/components/ui/command'
import { THEME_SEARCH_WORDS, useGlobalSearch, type SearchResult, type ThemeSearchResult } from '@/hooks/use-global-search'
import { useActiveTheme } from '@/hooks/use-studio-theme'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { announceHash } from '@/components/settings/shell/use-address-hash'
import { useSystemRoleOptional } from '@/contexts/role-context'
import { useUiStyleOptional } from '@/contexts/ui-style-context'
import { ThemeChoiceSync, styleChoices, useChooseStyle, useWantInstalledThemes } from '@/lib/theme-host/choice-sync'
import { mayLeaveFor } from './page/draft/ask-to-leave'
import { SettingsResults } from './settings-results'

const CATEGORY_META = {
  pages: { heading: 'Pages', icon: LayoutDashboard },
  // The activity feed: tickets, runs, Missions and routines, so the group is named for the page they are on.
  tasks: { heading: 'Activity', icon: ListTodo },
  agents: { heading: 'Agents', icon: Bot },
  memories: { heading: 'Memories', icon: Brain },
  socials: { heading: 'Socials', icon: Share2 },
} as const

/**
 * cmdk filters by value too: a result found by its keywords (a post's brief), or by its source for this query, must
 * match them. The id keeps two results with the same name apart.
 */
function itemValue(result: SearchResult): string {
  return [`${result.category}-${result.label}`, result.keywords, result.foundBy, result.id].filter(Boolean).join(' ')
}

function ResultGroup({
  results,
  category,
  onSelect,
}: {
  results: SearchResult[]
  category: SearchResult['category']
  onSelect: (result: SearchResult) => void
}) {
  if (results.length === 0) return null
  const meta = CATEGORY_META[category]
  const Icon = meta.icon

  return (
    <CommandGroup heading={meta.heading}>
      {results.map((result) => (
        <CommandItem
          key={result.id}
          value={itemValue(result)}
          onSelect={() => onSelect(result)}
        >
          <Icon className="mr-2 h-4 w-4 shrink-0 opacity-70" />
          <div className="flex flex-col gap-0.5 overflow-hidden">
            <span className="truncate">{result.label}</span>
            {result.description && (
              <span className="truncate text-xs text-muted-foreground">
                {result.description}
              </span>
            )}
          </div>
        </CommandItem>
      ))}
    </CommandGroup>
  )
}

const THEMES_HEADING = 'Themes'

/** cmdk filters by value too: a style is kept for its words ('theme', 'style') as for its name. */
function themeItemValue(result: ThemeSearchResult): string {
  return [`themes-${result.label}`, ...THEME_SEARCH_WORDS, result.description].filter(Boolean).join(' ')
}

/** PRD-261 A-02c: the styles ⌘K switches to; choosing one is the theme menu's pick. */
function ThemeGroup({ results, onSelect }: { results: ThemeSearchResult[]; onSelect: (result: ThemeSearchResult) => void }) {
  if (results.length === 0) return null
  return (
    <CommandGroup heading={THEMES_HEADING}>
      {results.map((result) => (
        <CommandItem key={result.id} value={themeItemValue(result)} onSelect={() => onSelect(result)}>
          <Palette className="mr-2 h-4 w-4 shrink-0 opacity-70" />
          <div className="flex flex-col gap-0.5 overflow-hidden">
            <span className="truncate">{result.label}</span>
            {result.description && <span className="truncate text-xs text-muted-foreground">{result.description}</span>}
          </div>
        </CommandItem>
      ))}
    </CommandGroup>
  )
}

/** Classic, Studio and the workspace's installed themes, or none outside the style provider. */
function useStyleChoices() {
  const installed = useUiStyleOptional()?.installedThemes
  return useMemo(() => (installed === undefined ? undefined : styleChoices(installed)), [installed])
}

/**
 * The ⌘K dialog. It also mounts ThemeChoiceSync, for where it is drawn without its host; in the app the host
 * (components/global-search-host.tsx) keeps one mounted from the start, and this one finds the workspace already checked.
 */
export function GlobalSearch() {
  const router = useRouter()
  const workspace = useWorkspaceOptional()?.workspace
  // PRD-251 D1: the Socials page and posts are searched only where Socials is offered and on.
  const socials = workspace?.socials
  // PRD-315 8.2: whose Settings to search is known only for a signed-in person in a workspace.
  const hasSettings = useSystemRoleOptional() !== null && Boolean(workspace?.id)
  // PRD-260 M90, PRD-261 A-02b: under a theme, its own pages (its registry entry's nav) are found too.
  const themeNav = useActiveTheme()?.nav
  const chooseStyle = useChooseStyle()
  const {
    open,
    query,
    setQuery,
    loading,
    error,
    pages,
    themes,
    tasks,
    agents,
    memories,
    socials: posts,
    handleOpenChange,
  } = useGlobalSearch(socials, themeNav, useStyleChoices())
  // The workspace's installs (its themes in the list) are fetched only once ⌘K first opens.
  useWantInstalledThemes(open)

  const handleSelect = (result: SearchResult) => {
    handleOpenChange(false)
    if (result.external) window.open(result.path, '_blank', 'noopener,noreferrer')
    else if (mayLeaveFor(result.path)) router.push(result.path)
  }

  const handleSettingsSelect = (href: string) => {
    handleOpenChange(false)
    if (!mayLeaveFor(href)) return
    // On the section already open the router draws nothing again: the hash is told to it, as Settings search does.
    announceHash(href)
    router.push(href)
  }

  const handleThemeSelect = (result: ThemeSearchResult) => {
    handleOpenChange(false)
    chooseStyle(result.style)
  }

  const hasApiResults = tasks.length > 0 || agents.length > 0 || memories.length > 0 || posts.length > 0
  const hasAnyResults = pages.length > 0 || themes.length > 0 || hasApiResults

  return (
    <>
      <ThemeChoiceSync />
      <CommandDialog open={open} onOpenChange={handleOpenChange}>
        <CommandInput
          placeholder="Search pages, settings, tickets, agents, memories..."
          value={query}
          onValueChange={setQuery}
        />
        <CommandList>
          {loading && <CommandEmpty>Searching...</CommandEmpty>}
          {!loading && error && (
            <div className="px-3 py-3 text-sm text-destructive" role="alert">
              {error}
            </div>
          )}
          {!loading && !error && !hasAnyResults && (
            <CommandEmpty>No results found.</CommandEmpty>
          )}

          <ResultGroup results={pages} category="pages" onSelect={handleSelect} />
          <ThemeGroup results={themes} onSelect={handleThemeSelect} />
          {hasSettings && query.trim() !== '' && <SettingsResults query={query} onSelect={handleSettingsSelect} />}

          {(pages.length > 0 || themes.length > 0) && hasApiResults && <CommandSeparator />}

          <ResultGroup results={tasks} category="tasks" onSelect={handleSelect} />
          <ResultGroup results={agents} category="agents" onSelect={handleSelect} />
          <ResultGroup results={memories} category="memories" onSelect={handleSelect} />
          <ResultGroup results={posts} category="socials" onSelect={handleSelect} />
        </CommandList>
      </CommandDialog>
    </>
  )
}
