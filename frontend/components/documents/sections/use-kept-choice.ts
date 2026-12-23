'use client'

/**
 * PRD-291 §4.10, D6 — the Knowledge Base's choices that survive a move between its sections.
 *
 * The page was one mounted component, so what a person picked stayed while they moved between Documents, Database,
 * CodeGraph, Knowledge Graph and Memory. Each section is now its own address and the page mounts again on every move
 * (the section row, the menu's sub-entries, Back and Forward), so four choices are kept here, outside React, in one
 * small store like the menu's (lib/menu/store.ts):
 *
 * - `team`: the team filter (PRD-158 S3, use-kept-team-filter.ts);
 * - `database-source`: the database source every Database tab works on (PRD-160 S4), by id;
 * - `database-tab` and `documents-tab`: the open tab inside Database and inside Documents.
 *
 * They live as long as the app stays open, as the mounted page's state did: in memory, never in the browser's
 * storage, so a reload starts from the defaults again, as before. Each is kept per workspace, because a team, a source
 * or a tab of one workspace means nothing in another. The server render never keeps anything: only a person's pick
 * writes here. What a section does with a kept value that is no longer valid (a source deleted since) is its own
 * rule: `keptOneOf` for a tab.
 *
 * Not kept, on purpose, so they reset on a move as a fresh page: the picked search result, an opened storage
 * provider's browser, and every open dialog.
 */
import { useCallback, useSyncExternalStore } from 'react'

/** The choices this store keeps. */
export type KeptChoice = 'team' | 'database-source' | 'database-tab' | 'documents-tab'

/** The key for a page drawn before its workspace is known. */
const NO_WORKSPACE = ''

/** Each kept choice, by choice and workspace; a choice not named here is at its default. */
let kept: ReadonlyMap<string, string> = new Map()
const listeners = new Set<() => void>()

function keyOf(choice: KeptChoice, workspaceKey: string): string {
  return JSON.stringify([choice, workspaceKey])
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

function keep(key: string, value: string | null): void {
  const next = new Map(kept)
  if (value === null) next.delete(key)
  else next.set(key, value)
  kept = next
  listeners.forEach((listener) => listener())
}

const NOTHING_ON_THE_SERVER = (): string | null => null

/**
 * The value kept for `choice` in `workspaceId` (null: none, the default), and the setter that keeps a new one (null
 * goes back to the default). Every mount in the same workspace reads the same value until the app is reloaded.
 */
export function useKeptChoice(
  choice: KeptChoice,
  workspaceId: string | null | undefined,
): readonly [string | null, (value: string | null) => void] {
  const key = keyOf(choice, workspaceId ?? NO_WORKSPACE)
  const read = useCallback(() => kept.get(key) ?? null, [key])
  const value = useSyncExternalStore(subscribe, read, NOTHING_ON_THE_SERVER)
  const setValue = useCallback((next: string | null) => keep(key, next), [key])
  return [value, setValue] as const
}

/** `value` when it is one of `allowed`, else `fallback`: a kept tab id that is not one of the tabs opens the default. */
export function keptOneOf(value: string | null, allowed: readonly string[], fallback: string): string {
  return value !== null && allowed.includes(value) ? value : fallback
}
