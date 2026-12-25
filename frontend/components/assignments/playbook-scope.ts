/**
 * Which Playbooks the All, Mine, Workspace and Imported choices hold, for the Classic and the Studio library alike.
 */
import { useMemo } from 'react'
import { useUser } from '@/lib/auth-hooks'

export type PlaybookScope = 'all' | 'mine' | 'workspace' | 'imported'

/** What a scope reads of a Playbook. */
export interface ScopedPlaybook {
  /** Set by the server to the maker's email, or "system". */
  created_by?: string | null
  created_by_user_id?: number | null
  workspace_id?: string | null
  cloned_from_id?: number | null
  owner_type?: string | null
  is_marketplace_item?: boolean | null
}

/** The person looking: how `created_by` names them, and their number, when they have one. */
export interface PlaybookReader {
  readonly name: string
  readonly userNumber: number
}

function isMine(playbook: ScopedPlaybook, reader: PlaybookReader): boolean {
  if (reader.name && playbook.created_by === reader.name) return true
  return playbook.created_by_user_id != null && playbook.created_by_user_id === reader.userNumber
}

function isImported(playbook: ScopedPlaybook): boolean {
  return playbook.cloned_from_id != null || playbook.owner_type === 'marketplace' || playbook.is_marketplace_item === true
}

export function inPlaybookScope(playbook: ScopedPlaybook, scope: PlaybookScope, reader: PlaybookReader): boolean {
  if (scope === 'all') return true
  if (scope === 'mine') return isMine(playbook, reader)
  if (scope === 'imported') return isImported(playbook)
  return playbook.workspace_id != null && !isMine(playbook, reader) && !isImported(playbook)
}

export function usePlaybookReader(): PlaybookReader {
  const { user } = useUser()
  const name = user?.primaryEmailAddress?.emailAddress || user?.id || ''
  const userNumber = user?.id ? Number(user.id) : NaN
  return useMemo(() => ({ name, userNumber }), [name, userNumber])
}
