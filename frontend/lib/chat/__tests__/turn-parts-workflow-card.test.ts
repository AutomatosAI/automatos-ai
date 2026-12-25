/** PRD-320 US-204: the workflow card of a reply, live and saved. */
import { expect, it } from 'vitest'

import { liveTurnPartsFromToolData, turnPartsOf, workflowCardOfMessage } from '../turn-parts'

const ID = '7b0c1f7e-0000-4000-8000-000000000001'
const draft = { type: 'workflow_card@1', kind: 'draft', id: ID }

it('reads the last good card, live and saved', () => {
  const start = { type: 'workflow_card@1', kind: 'start', id: ID, facts: { pull: 12 } }
  expect(turnPartsOf([draft, start]).workflowCard).toEqual({ kind: 'start', id: ID, facts: { pull: 12 } })
  expect(liveTurnPartsFromToolData({ type: 'tool-data', data: { turn_parts: [draft] } })?.workflowCard).toEqual({ kind: 'draft', id: ID })
  const parts = [draft] as never
  expect(workflowCardOfMessage({ role: 'assistant', parts })).toEqual({ kind: 'draft', id: ID })
  expect(workflowCardOfMessage({ role: 'user', parts })).toBeUndefined()
})

it('leaves out what is not a card', () => {
  for (const bad of [{ ...draft, id: '../../x' }, { ...draft, kind: 'save' }, { ...draft, id: 7 }, null, 'x']) expect(turnPartsOf([bad]).workflowCard).toBeUndefined()
})
