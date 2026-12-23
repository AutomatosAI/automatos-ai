'use client'

/**
 * PRD-291 §4.10, D6 — the Knowledge Base's team filter (PRD-158 S3) survives a move between its sections.
 *
 * The team is one of the choices the Knowledge Base keeps across a move (use-kept-choice.ts): per workspace, in
 * memory, for as long as the app is open, so a reload shows all teams again, as before, and a team of one workspace
 * never shows in another.
 */
import { useKeptChoice } from './use-kept-choice'

/**
 * The team `workspaceId`'s Knowledge Base is filtered to (null: all teams), and the setter the team filter calls.
 * Every mount of the page in the same workspace reads the same choice until the app is reloaded.
 */
export function useKeptTeamFilter(
  workspaceId: string | null | undefined,
): readonly [string | null, (team: string | null) => void] {
  return useKeptChoice('team', workspaceId)
}
