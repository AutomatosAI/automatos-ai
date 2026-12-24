'use client'

import { useState, useEffect, useRef, useCallback, useMemo } from 'react'
import { apiClient, type WorkspaceSocialsState } from '@/lib/api-client'
import type { ThemeChoiceEntry } from '@/lib/theme-host/choice-sync'
import type { ThemeNavItem, UiStyle } from '@/lib/theme-host/registry-types'
import { agentHref } from '@/lib/agents/agent-address'
import { feedItemHref, ticketHref } from '@/lib/ticket-links'
import { sectionHref } from '@/lib/command-center/sections'
import { memorySearchHref } from '@/lib/documents/memory-link'
import { SOCIALS_PAGE, menuPages, searchMenuPages, type MenuPage } from '@/lib/menu/pages'
import { useNavMenuState } from '@/components/layout/nav-sub-entries/use-nav-menu'
import { SOCIAL_STATUS_LABELS } from '@/components/deliverables/socials/socials-status'
import { boardStatusWord } from '@/components/activity/board-status-word'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { closeSearch, setSearchOpen, setSearchQuery, useSearchOpen, useSearchQuery } from '@/hooks/use-search-state'

const ACTIVITY_HREF = sectionHref('activity')

export interface SearchResult {
  id: string
  label: string
  description?: string
  category: 'pages' | 'tasks' | 'agents' | 'memories' | 'socials'
  path: string
  icon?: string
  /** More text the result was found by (a post's brief): the dialog keeps it listed when the query matches it. */
  keywords?: string
  /** The query its source found it by: the dialog keeps it listed for that query, whatever its label says. */
  foundBy?: string
  /** Opens in a new tab (Docs). */
  external?: boolean
}

/** PRD-261 A-02c: a style ⌘K switches to (Classic, Studio or an installed theme). */
export interface ThemeSearchResult {
  id: string
  label: string
  /** The entry's note (choice-sync.ts themeChoiceEntries): 'Private · opt in first', 'Signed by Automatos' or 'Private · not reviewed'. */
  description?: string
  style: UiStyle
}

// PRD-251 S2.1: the Socials page is listed only while the platform offers Socials.
const SOCIALS_RESULT: SearchResult = {
  id: `nav-${SOCIALS_PAGE.id}`, label: SOCIALS_PAGE.label, category: 'pages', path: SOCIALS_PAGE.href,
}
const NO_PAGES: readonly SearchResult[] = []

/** No theme is the style: no theme pages. */
const NO_THEME_NAV: readonly ThemeNavItem[] = []

/**
 * PRD-260 M90, PRD-261 A-02b: the active theme's own pages (its registry entry's `nav`), listed
 * only while that theme is the style (elsewhere they show a note), after the menu's pages.
 */
function themePages(nav: readonly ThemeNavItem[]): SearchResult[] {
  return nav.map((item) => ({ id: item.id, label: item.label, category: 'pages' as const, path: item.path }))
}

/** No style choices given (outside the style provider): ⌘K lists no themes. */
const NO_STYLE_CHOICES: readonly ThemeChoiceEntry[] = []

/** Words that list every style, as a page's name lists that page. */
export const THEME_SEARCH_WORDS: readonly string[] = ['theme', 'style', 'appearance']

/**
 * PRD-261 A-02c: the styles ⌘K offers, by name; all of them with no query, or when a query of
 * MIN_QUERY_CHARS or more starts one of THEME_SEARCH_WORDS.
 */
function filterThemes(query: string, choices: readonly ThemeChoiceEntry[]): ThemeSearchResult[] {
  const lower = query.toLowerCase()
  const byWord = lower.length >= MIN_QUERY_CHARS && THEME_SEARCH_WORDS.some((word) => word.startsWith(lower))
  const everyStyle = lower === '' || byWord
  return choices
    .filter((choice) => everyStyle || choice.name.toLowerCase().includes(lower))
    .map((choice) => ({
      id: `theme-${choice.style}`,
      label: choice.name,
      description: choice.note ?? undefined,
      style: choice.style,
    }))
}

/** The query waits this long after the last keystroke, and needs this many characters. */
const SEARCH_DEBOUNCE_MS = 300
const MIN_QUERY_CHARS = 2
/** Posts listed per search, as the other sources ask for `limit=5`. */
const SOCIAL_POSTS_SHOWN = 5

/** A page of the served menu; one under an entry says which. */
function menuPageResult(page: MenuPage, query: string): SearchResult {
  return {
    id: `nav-${page.id}`,
    label: page.label,
    description: page.under ?? undefined,
    category: 'pages',
    path: page.href,
    external: page.external,
    foundBy: query,
  }
}

/** PRD-315 8.2: the menu's pages by any of their names, then Socials and the theme's own pages by theirs. */
function filterPages(query: string, menu: readonly MenuPage[], added: readonly SearchResult[]): SearchResult[] {
  const lower = query.toLowerCase()
  return [
    ...searchMenuPages(menu, query).map((page) => menuPageResult(page, query)),
    ...added.filter((page) => page.label.toLowerCase().includes(lower)),
  ]
}

/** A ticket, as GET /api/v1/tasks lists it: the fields a result shows. */
interface ListedTicket {
  readonly id: number
  readonly title?: string | null
  readonly status?: string | null
  readonly number?: string | null
  readonly agent?: { readonly name?: string | null } | null
}

/** Activity that is no ticket: chats, routines and Playbook runs. The feed takes no search, so its newest are matched here. */
const RECENT_ACTIVITY = '/api/activity/feed?type=chat,routine,recipe&limit=5'

// Errors propagate to the caller: the hook surfaces them rather than silently returning [].

/** The tickets whose title has the query in it, or whose number it is, however old they are. */
async function searchTickets(query: string): Promise<SearchResult[]> {
  const { tasks } = await apiClient.request<{ tasks?: ListedTicket[] }>(
    `/api/v1/tasks?search=${encodeURIComponent(query)}&limit=5`,
  )
  return (tasks ?? []).map((ticket) => ({
    id: `task-${ticket.id}`,
    label: ticket.title || 'Untitled',
    description: [ticket.number, boardStatusWord({ board_status: ticket.status }), ticket.agent?.name].filter(Boolean).join(' · '),
    category: 'tasks' as const,
    path: ticketHref(ticket.id),
    // A ticket found by its number has no such word in its title.
    foundBy: query,
  }))
}

async function readRecentActivity(): Promise<readonly ActivityFeedItem[]> {
  const { items } = await apiClient.request<{ items?: ActivityFeedItem[] }>(RECENT_ACTIVITY)
  return items ?? []
}

/** The recent activity whose name has the query in it; each opens the thing itself, as on the Activity tab. */
function matchingActivity(items: readonly ActivityFeedItem[], query: string): SearchResult[] {
  const lower = query.trim().toLowerCase()
  return items
    .filter((item) => (item.name ?? '').toLowerCase().includes(lower))
    .map((item) => ({
      id: `activity-${item.id}`,
      label: item.name,
      description: item.status,
      category: 'tasks' as const,
      path: feedItemHref(item) ?? ACTIVITY_HREF,
    }))
}

async function searchAgents(query: string): Promise<SearchResult[]> {
  const data = await apiClient.request<any>(`/api/agents/?search=${encodeURIComponent(query)}&limit=5`)
  const items = Array.isArray(data) ? data : data?.agents ?? data?.data ?? []
  return items.map((a: any) => ({
    id: `agent-${a.id}`,
    label: a.name || 'Unnamed Agent',
    description: a.role || a.skill || undefined,
    category: 'agents' as const,
    path: agentHref(a.id),
  }))
}

async function searchMemories(query: string): Promise<SearchResult[]> {
  const data = await apiClient.request<any>(`/api/v1/memory/browse?query=${encodeURIComponent(query)}&limit=5`)
  const items = Array.isArray(data) ? data : data?.memories ?? data?.data ?? []
  return items.map((m: any) => {
    const content = m.memory || m.content || m.text || ''
    return {
      id: `memory-${m.id}`,
      label: content.length > 80 ? content.slice(0, 80) + '...' : content,
      description: m.created_at ? new Date(m.created_at).toLocaleDateString() : undefined,
      category: 'memories' as const,
      path: memorySearchHref(query),
      // Memory is searched by meaning, so its words need not be the query's.
      foundBy: query,
    }
  })
}

// PRD-251 S2.1: the posts whose title or brief holds the query (GET /api/socials/posts?q=),
// each opening in the Socials tab. Asked only while Socials is on: the route is 404 otherwise (D1).
async function searchSocialPosts(query: string): Promise<SearchResult[]> {
  const { posts } = await apiClient.listSocialPosts({ q: query })
  return posts.slice(0, SOCIAL_POSTS_SHOWN).map((post) => ({
    id: `social-post-${post.id}`,
    label: post.title,
    description: SOCIAL_STATUS_LABELS[post.status],
    category: 'socials' as const,
    path: `/deliverables?tab=socials&post=${encodeURIComponent(post.id)}`,
    keywords: post.brief ?? undefined,
  }))
}

interface ApiResults {
  tasks: SearchResult[]
  agents: SearchResult[]
  memories: SearchResult[]
  socials: SearchResult[]
}

const NO_RESULTS: ApiResults = { tasks: [], agents: [], memories: [], socials: [] }

const settledResults = (outcome: PromiseSettledResult<SearchResult[]>): SearchResult[] =>
  outcome.status === 'fulfilled' ? outcome.value : []

type ReadRecent = () => Promise<readonly ActivityFeedItem[]>

async function searchSources(
  query: string, withSocials: boolean, readRecent: ReadRecent,
): Promise<{ results: ApiResults; failed: number }> {
  // allSettled, not all: one source failing must not blank the others, and
  // a failure is surfaced (error state) rather than silently swallowed.
  const settled = await Promise.allSettled([
    searchTickets(query),
    readRecent().then((items) => matchingActivity(items, query)),
    searchAgents(query),
    searchMemories(query),
    withSocials ? searchSocialPosts(query) : Promise.resolve<SearchResult[]>([]),
  ])
  const [tickets, recent, agents, memories, socials] = settled.map(settledResults)
  const failed = settled.filter((outcome) => outcome.status === 'rejected').length
  return { results: { tasks: [...tickets, ...recent], agents, memories, socials }, failed }
}

/**
 * The recent activity, read once per search rather than once per pause in typing: it does not depend on the query.
 * `forget` drops it when the query is cleared; a read that failed is made again for the next query.
 */
function useRecentActivity(): { readonly read: ReadRecent; readonly forget: () => void } {
  const kept = useRef<ReturnType<ReadRecent> | null>(null)
  const forget = useCallback(() => { kept.current = null }, [])
  const read = useCallback<ReadRecent>(() => {
    if (kept.current !== null) return kept.current
    const reading = readRecentActivity()
    kept.current = reading
    reading.catch(() => {
      if (kept.current === reading) kept.current = null
    })
    return reading
  }, [])
  return { read, forget }
}

/** The API sources, searched once the query has settled; a newer query discards an older answer. */
function useSourceResults(query: string, withSocials: boolean) {
  const [results, setResults] = useState<ApiResults>(NO_RESULTS)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const generationRef = useRef(0)
  const { read, forget } = useRecentActivity()

  useEffect(() => {
    const generation = ++generationRef.current
    if (query.length < MIN_QUERY_CHARS) {
      forget()
      setResults(NO_RESULTS)
      setError(null)
      setLoading(false)
      return
    }
    setLoading(true)
    const timer = setTimeout(async () => {
      const { results: found, failed } = await searchSources(query, withSocials, read)
      if (generationRef.current !== generation) return
      setResults(found)
      setError(failed > 0 ? 'Some results could not be loaded. Try again.' : null)
      setLoading(false)
    }, SEARCH_DEBOUNCE_MS)
    return () => clearTimeout(timer)
  }, [query, withSocials, read, forget])

  return { results, loading, error }
}

/**
 * The global search. Its pages are the served menu's (PRD-315 8.2, lib/menu/pages.ts): entries, sub-entries and
 * modules, under the names the menu gives them. `socials` is the workspace's Socials state (PRD-251 D1): the
 * Socials page is listed while the platform offers it, and posts are searched while
 * this workspace has it on too. Without it (outside a workspace), neither. `themeNav`
 * (PRD-260 M90, PRD-261 A-02b) is the active theme's own pages, listed too. `styleChoices`
 * (PRD-261 A-02c, choice-sync.ts) are the styles it can switch to, returned as `themes`.
 */
export function useGlobalSearch(
  socials?: WorkspaceSocialsState | null,
  themeNav: readonly ThemeNavItem[] = NO_THEME_NAV,
  styleChoices: readonly ThemeChoiceEntry[] = NO_STYLE_CHOICES,
) {
  const open = useSearchOpen()
  const query = useSearchQuery()
  const socialsAvailable = socials?.available === true
  const socialsOn = socialsAvailable && socials?.enabled === true
  const { menu } = useNavMenuState()
  const inMenu = useMemo(() => menuPages(menu), [menu])
  const added = useMemo(
    () => [...(socialsAvailable ? [SOCIALS_RESULT] : NO_PAGES), ...themePages(themeNav)],
    [socialsAvailable, themeNav],
  )
  const pages = useMemo(() => filterPages(query, inMenu, added), [query, inMenu, added])
  const themes = useMemo(() => filterThemes(query, styleChoices), [query, styleChoices])
  const { results, loading, error } = useSourceResults(query, socialsOn)

  // Closing it empties it too: the cleared query clears the results.
  const handleOpenChange = useCallback((next: boolean) => {
    if (next) setSearchOpen(true)
    else closeSearch()
  }, [])

  return { open, query, setQuery: setSearchQuery, loading, error, pages, themes, ...results, handleOpenChange }
}
