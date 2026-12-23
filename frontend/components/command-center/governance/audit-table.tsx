'use client'

/**
 * PRD-313 US-301 — the audit log's rows. A person, an agent and a thing are buttons: each narrows the log to what
 * that person or agent did, or to that thing's own history.
 */
import type { ReactNode } from 'react'
import type { AuditLogRow } from '@/lib/api-client'
import type { AuditThing } from './audit-history'
import { ERASED, OUTSIDER, actorWord, detailSummary, resourceWords, when } from './audit-words'

interface AuditTableProps {
  readonly rows: readonly AuditLogRow[]
  readonly onPerson: (id: number) => void
  readonly onAgent: (id: number) => void
  readonly onThing: (thing: AuditThing) => void
}

function NarrowTo({ label, onClick, children }: { readonly label: string; readonly onClick: () => void; readonly children: ReactNode }) {
  return (
    <button type="button" aria-label={label} onClick={onClick} className="text-left underline-offset-4 hover:underline focus-visible:underline">
      {children}
    </button>
  )
}

/** Who did it: the kind of actor, then the agent and the person it worked for. */
function Actor({ row, onPerson, onAgent }: Pick<AuditTableProps, 'onPerson' | 'onAgent'> & { readonly row: AuditLogRow }) {
  const { agent, person, user_id: userId } = row
  const agentId = Number(row.details?.agent_id)
  return (
    <>
      <div>{actorWord(row.actor_type)}</div>
      {agent && <div><NarrowTo label={`Only what ${agent} did`} onClick={() => onAgent(agentId)}>{agent}</NarrowTo></div>}
      {person && userId !== null && (
        <div><NarrowTo label={`Only what ${person} did`} onClick={() => onPerson(userId)}>{person}</NarrowTo></div>
      )}
      {row.outsider && userId !== null && (
        <div><NarrowTo label="Only what this person did" onClick={() => onPerson(userId)}>{OUTSIDER}</NarrowTo></div>
      )}
      {row.actor_erased && <div className="text-muted-foreground">{ERASED}</div>}
    </>
  )
}

function Thing({ row, onThing }: Pick<AuditTableProps, 'onThing'> & { readonly row: AuditLogRow }) {
  const words = resourceWords(row)
  const { resource_type: type, resource_id: id } = row
  if (!type || !id) return <>{words}</>
  return <NarrowTo label={`The history of ${words}`} onClick={() => onThing({ type, id })}>{words}</NarrowTo>
}

export function AuditTable({ rows, onPerson, onAgent, onThing }: AuditTableProps) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-muted-foreground">
          <tr>
            <th className="py-1 pr-3 font-medium">Time</th>
            <th className="py-1 pr-3 font-medium">Actor</th>
            <th className="py-1 pr-3 font-medium">Action</th>
            <th className="py-1 pr-3 font-medium">Resource</th>
            <th className="py-1 font-medium">Detail</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="border-t border-border/50 align-top">
              <td className="py-1 pr-3 whitespace-nowrap text-muted-foreground">{when(r.created_at)}</td>
              <td className="py-1 pr-3 whitespace-nowrap"><Actor row={r} onPerson={onPerson} onAgent={onAgent} /></td>
              <td className="py-1 pr-3 font-mono">{r.action}</td>
              <td className="py-1 pr-3"><Thing row={r} onThing={onThing} /></td>
              <td className="py-1 text-muted-foreground" title={JSON.stringify(r.details)}>{detailSummary(r)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
