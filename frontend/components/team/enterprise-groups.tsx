'use client'

/**
 * PRD-320 US-301: the groups of the organisation's identity provider, for an admin of the workspace.
 * An approval in a workflow can be for one of them. They are read at each sign-in and changed at the
 * provider, so this only shows them: who is in each, and when that was last read. Drawn as the
 * waiting people are (enterprise-waiting-people.tsx).
 */
import { useEffect, useState } from 'react'

import { fetchTeamGroups, type GroupPerson, type PeopleGroup, type TeamGroups } from '@/lib/enterprise/auth-api'
import { isWorkspaceAdmin, useEnterpriseSession } from '@/lib/enterprise/session-context'
import { formatRelative } from '@/lib/format-relative'

const nameOf = (person: GroupPerson): string => person.name || person.email || `Person ${person.user_id}`

function Group({ group, people }: { group: PeopleGroup; people: ReadonlyMap<number, GroupPerson> }) {
  return (
    <li className="space-y-1 p-4">
      <h3 className="break-words font-medium text-foreground">{group.name}</h3>
      {!group.counts && (
        <p className="break-words text-sm text-muted-foreground">From an earlier provider, {group.provider}. It does not count for approvals.</p>
      )}
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted-foreground">
        {group.people.flatMap((id) => {
          const person = people.get(id)
          return person ? [
            <li key={id}>
              <span className="text-foreground">{nameOf(person)}</span>
              {group.counts && person.read_at && ` · read ${formatRelative(person.read_at)}`}
            </li>,
          ] : []
        })}
      </ul>
    </li>
  )
}

/** Those whose groups are not known, with the reason. */
function NotKnown({ says, people }: { says: string; people: readonly GroupPerson[] }) {
  if (people.length === 0) return null
  return <p className="border-t border-border/30 p-4 text-sm text-muted-foreground">{says} {people.map(nameOf).join(', ')}.</p>
}

function useTeamGroups(workspaceId: string | null, enabled: boolean): { groups: TeamGroups | null; failed: boolean } {
  const [found, setFound] = useState<{ groups: TeamGroups | null; failed: boolean }>({ groups: null, failed: false })
  useEffect(() => {
    if (!enabled || !workspaceId) return undefined
    let left = false
    fetchTeamGroups(workspaceId).then(
      (groups) => { if (!left) setFound({ groups, failed: false }) },
      (error: unknown) => {
        console.error('[team] the groups could not be listed', error)
        if (!left) setFound({ groups: null, failed: true })
      },
    )
    return () => { left = true }
  }, [enabled, workspaceId])
  return found
}

export function EnterpriseGroups({ workspaceId }: { readonly workspaceId: string | null }) {
  const enabled = isWorkspaceAdmin(useEnterpriseSession())
  const { groups: found, failed } = useTeamGroups(workspaceId, enabled)
  if (!enabled || (!failed && !found?.read)) return null
  const people = new Map((found?.people ?? []).map((one) => [one.user_id, one]))
  return (
    <section aria-labelledby="team-groups-title" className="glass-card overflow-hidden rounded-xl border border-border/30">
      <div className="border-b border-border/30 bg-white/5 p-4">
        <h2 id="team-groups-title" className="font-medium text-foreground">Groups</h2>
        <p className="text-sm text-muted-foreground">
          A workflow can ask one of these for approval. They come from your organisation&apos;s identity provider. A change there counts from the person&apos;s next sign-in.
        </p>
      </div>
      {failed && <p role="alert" className="p-4 text-sm text-destructive">The groups could not be loaded. Try again in a moment.</p>}
      {found && found.groups.length === 0 && <p className="p-4 text-sm text-muted-foreground">Nobody here is in a group yet.</p>}
      {found && <ul className="divide-y divide-white/5">{found.groups.map((group) => <Group key={`${group.provider} ${group.name}`} group={group} people={people} />)}</ul>}
      {found && <NotKnown says="Not signed in since groups are read, so in none:" people={found.people.filter((one) => !one.read_at)} />}
      {found && <NotKnown says="The provider sent no groups at the last sign-in of" people={found.people.filter((one) => one.sent === false)} />}
    </section>
  )
}
