'use client'

/**
 * PRD-291 §4.10, D6 — the Knowledge Base's team filter (PRD-158 S3) survives a move between its sections.
 *
 * The page was one mounted component, so the team a person picked stayed while they moved between Documents,
 * Database, CodeGraph, Knowledge Graph and Memory. Each section is now its own address and the page mounts again
 * on every move (the section row, the menu's sub-entries, Back and Forward), so the choice is kept here, outside
 * React, in one small store like the menu's (lib/menu/store.ts).
 *
 * It lives as long as the app stays open, as the mounted page's state did: in memory, never in the browser's
 * storage, so a reload shows all teams again, as before. It is kept per workspace, because a team of one workspace
 * means nothing in another. The server render never keeps anything: only a person's pick writes here.
 */
import { useCallback, useSyncExternalStore } from 'react'

/** The key for a page drawn before its workspace is known. */
const NO_WORKSPACE = ''

/** The team each workspace's Knowledge Base is filtered to; a workspace not named shows all teams. */
let keptTeams: ReadonlyMap<string, string> = new Map()
const listeners = new Set<() => void>()

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

function keepTeam(workspaceKey: string, team: string | null): void {
  const next = new Map(keptTeams)
  if (team === null) next.delete(workspaceKey)
  else next.set(workspaceKey, team)
  keptTeams = next
  listeners.forEach((listener) => listener())
}

const NOTHING_ON_THE_SERVER = (): string | null => null

/**
 * The team `workspaceId`'s Knowledge Base is filtered to (null: all teams), and the setter the team filter calls.
 * Every mount of the page in the same workspace reads the same choice until the app is reloaded.
 */
export function useKeptTeamFilter(
  workspaceId: string | null | undefined,
): readonly [string | null, (team: string | null) => void] {
  const workspaceKey = workspaceId ?? NO_WORKSPACE
  const read = useCallback(() => keptTeams.get(workspaceKey) ?? null, [workspaceKey])
  const team = useSyncExternalStore(subscribe, read, NOTHING_ON_THE_SERVER)
  const setTeam = useCallback((next: string | null) => keepTeam(workspaceKey, next), [workspaceKey])
  return [team, setTeam] as const
}
