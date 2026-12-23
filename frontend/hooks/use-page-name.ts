'use client'

/**
 * PRD-315 8.1 — the name of the page on screen, as the served menu (or Settings) has it, and the name of the one
 * thing it shows, where it shows one: an agent, a Mission, a chat, a room. A dashboard's name is its row in the menu.
 *
 * A thing's name is read from what its page has already loaded (its query, the chat's session), never asked for
 * here: until it is known the page's name stands.
 */
import { useCallback, useMemo, useSyncExternalStore } from 'react'
import { notifyManager, useQueryClient } from '@tanstack/react-query'
import type { QueryClient, QueryKey } from '@tanstack/react-query'
import { usePathname, useSearchParams } from 'next/navigation'

import { useNavMenuState } from '@/components/layout/nav-sub-entries/use-nav-menu'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { missionQueryKeys } from '@/hooks/use-missions-api'
import { roomsQueryKeys } from '@/hooks/use-rooms'
import { useActiveTheme } from '@/hooks/use-studio-theme'
import { PAGE_TAB_PARAM } from '@/lib/menu/pages'
import { missionDisplayTitle } from '@/lib/missions/display-title'
import { pageName } from '@/lib/page-title'
import { ROOMS_HREF, ROOM_PARAM } from '@/lib/rooms/constants'
import type { ThemeNavItem } from '@/lib/theme-host/registry-types'
import { useChatSessionStore } from '@/stores/chat-session-store'

const CHAT_HREF = '/chat'
const AGENT_PATH = /^\/agents\/(\d+)(?:\/|$)/
const MISSION_PATH = /^\/missions\/([^/]+)$/
const NO_THEME_NAV: readonly ThemeNavItem[] = []

type Loaded = Readonly<Record<string, unknown>>

/** One thing a page shows: the query its page reads it by, and its name in the answer. */
interface ShownThing {
  readonly queryKey: QueryKey
  readonly nameOf: (loaded: Loaded) => unknown
}

const missionName = ({ goal, config }: Loaded) =>
  typeof goal === 'string' ? missionDisplayTitle(goal, config as Record<string, unknown> | null) : null

function thingAt(pathname: string, roomId: string | null): ShownThing | null {
  const agentId = AGENT_PATH.exec(pathname)?.[1]
  if (agentId) return { queryKey: agentQueryKeys.agent(agentId), nameOf: (loaded) => loaded.name }
  const missionId = MISSION_PATH.exec(pathname)?.[1]
  if (missionId) return { queryKey: missionQueryKeys.detail(missionId), nameOf: missionName }
  if (pathname === ROOMS_HREF && roomId) return { queryKey: roomsQueryKeys.room(roomId), nameOf: (loaded) => loaded.title }
  return null
}

function loadedName(client: QueryClient, thing: ShownThing | null): string | null {
  if (thing === null) return null
  const names = client.getQueriesData<unknown>({ queryKey: thing.queryKey }).map(([, data]) =>
    typeof data === 'object' && data !== null ? thing.nameOf(data as Loaded) : null)
  return names.find((name): name is string => typeof name === 'string' && name.trim() !== '') ?? null
}

/** The thing's name once its page has loaded it, followed when it is renamed. */
function useLoadedName(thing: ShownThing | null): string | null {
  const client = useQueryClient()
  const subscribe = useCallback(
    (onChange: () => void) => client.getQueryCache().subscribe(notifyManager.batchCalls(onChange)),
    [client],
  )
  return useSyncExternalStore(subscribe, () => loadedName(client, thing), () => null)
}

/** The name of the chat on screen, once it has one. */
function useOpenChatName(onChat: boolean): string | null {
  return useChatSessionStore(({ session }) =>
    onChat && session.activeChatId !== null ? session.titles[session.activeChatId] || null : null)
}

/** The page's name as the menu, Settings or the theme has it: what its heading says too. */
export function usePageLabel(): string | null {
  const pathname = usePathname()
  const tab = useSearchParams()?.get(PAGE_TAB_PARAM) ?? null
  const { menu } = useNavMenuState()
  const themeNav = useActiveTheme()?.nav ?? NO_THEME_NAV
  return useMemo(
    () => (pathname === null ? null : pageName({ pathname, tab, menu, themeNav })),
    [pathname, tab, menu, themeNav],
  )
}

/** The name of the thing on screen, else the page's; null where neither is known. */
export function usePageName(): string | null {
  const pathname = usePathname() ?? ''
  const roomId = useSearchParams()?.get(ROOM_PARAM) ?? null
  const thing = useMemo(() => thingAt(pathname, roomId), [pathname, roomId])
  const loaded = useLoadedName(thing)
  const chat = useOpenChatName(pathname === CHAT_HREF)
  const label = usePageLabel()
  return loaded ?? chat ?? label
}
