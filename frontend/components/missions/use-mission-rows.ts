'use client'

/**
 * The rows of the Missions list, for one of its filters and what is typed in its search.
 *
 * The server answers a page of Missions of one state, newest first. A filter that covers several states asks for each
 * and puts the answers together, so an old Mission that waits for somebody is in its filter however many newer ones
 * there are. The rows come a page at a time (`showMore`). A search looks through every Mission of the filter: through
 * the rows on hand at once, and through all of them as soon as they have been read.
 */
import { useState } from 'react'
import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import { toast } from 'sonner'
import { missionQueryKeys } from '@/hooks/use-missions-api'
import { apiClient } from '@/lib/api-client'
import type { MissionListResponse, MissionResponse, RunState } from '@/types/missions'

/** How many Missions of each state are read at a time for the list, and how many matches of a search show at first. */
const PAGE_SIZE = 50
/** The most the server gives in one answer, for reading them all (orchestrator/api/missions.py). */
const LARGEST_PAGE = 100
const FRESH_MS = 15_000
const READ_AGAIN_MS = 30_000
const READ_ALL_AGAIN_MS = 60_000

/** What is asked for: some states, or Missions of any (null). */
type States = readonly (RunState | null)[]

const ANY_STATE: States = [null]

interface PageAsked {
  readonly states: States
  readonly offset: number
}

interface MissionPage {
  readonly missions: readonly MissionResponse[]
  readonly total: number
  /** The page after it, of the states that have more; undefined at the end. */
  readonly next?: PageAsked
}

export interface MissionRows {
  readonly missions: readonly MissionResponse[]
  /** How many there are in all: in the filter, or matching the search as far as it has read. */
  readonly total: number
  readonly loading: boolean
  /** A search is still reading the Missions that were not on hand. */
  readonly searchingOlder: boolean
  /** The Missions, or the older ones a search needs, could not be read. */
  readonly failed: boolean
  readonly hasMore: boolean
  readonly loadingMore: boolean
  readonly showMore: () => void
  readonly refetch: () => void
}

function addressOf(state: RunState | null, limit: number, offset: number): string {
  const query = new URLSearchParams()
  if (state) query.set('state', state)
  query.set('limit', String(limit))
  if (offset) query.set('offset', String(offset))
  return `/api/missions?${query.toString()}`
}

async function readPage({ states, offset }: PageAsked, limit: number): Promise<MissionPage> {
  const answers = await Promise.all(
    states.map((state) => apiClient.request<MissionListResponse>(addressOf(state, limit, offset))),
  )
  const after = offset + limit
  const unread = states.filter((_, index) => answers[index].total > after)
  return {
    missions: answers.flatMap((answer) => answer.missions),
    total: answers.reduce((sum, answer) => sum + answer.total, 0),
    ...(unread.length > 0 ? { next: { states: unread, offset: after } } : {}),
  }
}

async function readEvery(states: States): Promise<readonly MissionResponse[]> {
  const pages: MissionPage[] = []
  let next: PageAsked | undefined = { states, offset: 0 }
  while (next) {
    const page: MissionPage = await readPage(next, LARGEST_PAGE)
    pages.push(page)
    next = page.next
  }
  return inOrder(pages)
}

/** The Missions of some pages, newest first. One that moved between two answers is in both, and is listed once. */
function inOrder(pages: readonly MissionPage[]): readonly MissionResponse[] {
  const byId = new Map(pages.flatMap((page) => page.missions).map((mission) => [mission.id, mission]))
  return [...byId.values()].sort((a, b) => (b.created_at ?? '').localeCompare(a.created_at ?? ''))
}

function useMissionPages(states: States) {
  return useInfiniteQuery<MissionPage>({
    queryKey: [...missionQueryKeys.all, 'pages', states],
    queryFn: ({ pageParam }) => readPage((pageParam as PageAsked | undefined) ?? { states, offset: 0 }, PAGE_SIZE),
    getNextPageParam: (last) => last.next,
    staleTime: FRESH_MS,
    refetchInterval: READ_AGAIN_MS,
  })
}

function useEveryMission(states: States, enabled: boolean) {
  return useQuery({
    queryKey: [...missionQueryKeys.all, 'every', states],
    queryFn: () => readEvery(states),
    enabled,
    staleTime: FRESH_MS,
    refetchInterval: READ_ALL_AGAIN_MS,
  })
}

export function useMissionRows(states: States = ANY_STATE, search = ''): MissionRows {
  const wanted = search.trim().toLowerCase()
  const searching = wanted !== ''
  const pages = useMissionPages(states)
  const needsOlder = searching && Boolean(pages.hasNextPage)
  const every = useEveryMission(states, needsOlder)
  /** How many matches are shown, for the search it was asked in: another search starts from the first page again. */
  const [asked, setAsked] = useState({ wanted: '', count: PAGE_SIZE })
  const matchesShown = asked.wanted === wanted ? asked.count : PAGE_SIZE

  const onHand = inOrder(pages.data?.pages ?? [])
  const looked = needsOlder && every.data ? every.data : onHand
  const matches = searching ? looked.filter((mission) => mission.goal.toLowerCase().includes(wanted)) : looked
  const olderFailed = needsOlder && every.isError && !every.data

  const showMore = async () => {
    if (searching) {
      setAsked({ wanted, count: matchesShown + PAGE_SIZE })
      return
    }
    const next = await pages.fetchNextPage()
    if (next.isError) toast.error('Could not load more Missions')
  }

  return {
    missions: searching ? matches.slice(0, matchesShown) : matches,
    total: searching ? matches.length : (pages.data?.pages[0]?.total ?? 0),
    loading: pages.isLoading,
    searchingOlder: needsOlder && !every.data && !olderFailed,
    failed: (pages.isError && !pages.data) || olderFailed,
    hasMore: searching ? matches.length > matchesShown : Boolean(pages.hasNextPage),
    loadingMore: pages.isFetchingNextPage,
    showMore: () => void showMore(),
    refetch: () => {
      void pages.refetch()
      if (needsOlder) void every.refetch()
    },
  }
}
