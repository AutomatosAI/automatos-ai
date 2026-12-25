/**
 * PRD-320 US-204 and US-208: the `workflow_card@1` part, the one workflow a reply drafted or offers to start, read off the wire
 * with checks as ./turn-parts.ts reads the other parts. It carries an id, and for a start the facts Auto knew
 * (modules/tools/execution/workflow_card.py). A part that is not that is left out, never thrown on.
 */
import { recordOf } from '@/lib/proactive/wire'
import type { TurnWorkflowCard } from '@/types'

export const WORKFLOW_CARD_PART = 'workflow_card@1'
const UUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/

function workflowCardOfPart(value: unknown): TurnWorkflowCard | undefined {
  const part = recordOf(value)
  if (part?.type !== WORKFLOW_CARD_PART || typeof part.id !== 'string' || !UUID.test(part.id)) return undefined
  if (part.kind === 'draft') return { kind: 'draft', id: part.id }
  return part.kind === 'start' ? { kind: 'start', id: part.id, facts: recordOf(part.facts) ?? {} } : undefined
}

/** The card a list of parts holds: the last good one, or undefined. */
export function workflowCardOfParts(parts: readonly unknown[]): TurnWorkflowCard | undefined {
  return parts.map(workflowCardOfPart).filter((card): card is TurnWorkflowCard => card !== undefined).at(-1)
}
