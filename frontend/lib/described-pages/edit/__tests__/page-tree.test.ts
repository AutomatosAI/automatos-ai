/**
 * PRD-288 Wave 3 (§11.4) on PRD-300's message (US-221): the shape of a module's page in the editor. The moves and
 * the removal are the dashboards' own edits with this page's sentences; adding is the module page's. Every edit
 * answers `{message, refused}` and never changes the message it is given (each one here is deep frozen).
 */
import { describe, expect, it } from 'vitest'

import type { PageMessage } from '@/lib/dashboards/types'

import { CANNOT_MOVE_ROOT, CANNOT_REMOVE_ROOT, NOT_ON_PAGE, NO_PLACE_TO_ADD, TOO_MANY_COMPONENTS } from '../labels'
import { addPart, addRefusal, movePart, newComponentId, outline, removeModulePart } from '../page-tree'
import { DOCUMENT, deepFreeze, messageOf, partsOf } from './page-fixtures'

const frozen = (): PageMessage => deepFreeze(structuredClone(DOCUMENT))
const ids = (message: PageMessage) => partsOf(message).map((part) => part.id)
const rootChildren = (message: PageMessage) => partsOf(message)[0].children
/** The catalogue's grammar for a component's id: no hyphen (PRD-300 §5.2). */
const ID_GRAMMAR = /^[a-z][a-z0-9_]{0,31}$/

const NESTED: PageMessage = deepFreeze(
  messageOf([
    { id: 'root', component: 'Stack', children: ['cols', 'tail'] },
    { id: 'cols', component: 'Columns', children: ['a', 'b'] },
    { id: 'a', component: 'Text', text: 'A' },
    { id: 'b', component: 'Text', text: 'B' },
    { id: 'tail', component: 'Text', text: 'T' },
  ]),
)

describe('outline', () => {
  it('lists the parts depth first with what each may do', () => {
    const rows = outline(NESTED)
    expect(rows.map((row) => [row.component.id, row.depth])).toEqual([['root', 0], ['cols', 1], ['a', 2], ['b', 2], ['tail', 1]])
    expect(rows[0].canRemove).toBe(false)
    expect(rows[1]).toMatchObject({ canMoveUp: false, canMoveDown: true })
  })
})

describe('movePart', () => {
  it('moves a part up and down in a new message', () => {
    const message = frozen()
    expect(rootChildren(movePart(message, 'open', 'up').message)).toEqual(['open', 'counts', 'intro'])
    expect(rootChildren(movePart(message, 'open', 'down').message)).toEqual(['counts', 'intro', 'open'])
    expect(rootChildren(message)).toEqual(['counts', 'open', 'intro'])
  })

  it('stays put at the ends and for the top of the page, with a sentence', () => {
    const message = frozen()
    expect(movePart(message, 'counts', 'up')).toMatchObject({ message })
    expect(movePart(message, 'counts', 'up').refused).not.toBeNull()
    expect(movePart(message, 'intro', 'down').refused).not.toBeNull()
    expect(movePart(message, 'root', 'up')).toEqual({ message, refused: CANNOT_MOVE_ROOT })
    expect(movePart(message, 'ghost', 'up')).toEqual({ message, refused: NOT_ON_PAGE })
  })
})

describe('removeModulePart', () => {
  it('removes a part and its id from its parent', () => {
    const result = removeModulePart(frozen(), 'open')
    expect(result.refused).toBeNull()
    expect(ids(result.message)).toEqual(['root', 'counts', 'intro'])
    expect(rootChildren(result.message)).toEqual(['counts', 'intro'])
  })

  it('takes a container’s children with it', () => {
    expect(ids(removeModulePart(NESTED, 'cols').message)).toEqual(['root', 'tail'])
  })

  it('refuses root, a part a container needs, and a part that is not there', () => {
    expect(removeModulePart(NESTED, 'root')).toEqual({ message: NESTED, refused: CANNOT_REMOVE_ROOT })
    const columns = removeModulePart(NESTED, 'a')
    expect(columns.message).toBe(NESTED)
    expect(columns.refused).toContain('at least 2')
    const single = deepFreeze(messageOf([
      { id: 'root', component: 'Stack', children: ['t'] },
      { id: 't', component: 'Text', text: 'x' },
    ]))
    expect(removeModulePart(single, 't').refused).toContain('at least 1')
    expect(removeModulePart(NESTED, 'nope')).toEqual({ message: NESTED, refused: NOT_ON_PAGE })
  })
})

describe('addPart', () => {
  it('adds a Tiles with one tile, a list with the title field, a Text and a Heading under root', () => {
    const steps = [
      { kind: 'Tiles', type: 'incident', label: 'Incident' },
      { kind: 'RecordList', type: 'incident', titleField: 'summary' },
      { kind: 'Text' },
      { kind: 'Heading' },
    ] as const
    const message = steps.reduce((current, spec) => {
      const result = addPart(current, spec)
      expect(result.refused).toBeNull()
      return result.message
    }, frozen())
    const added = partsOf(message).slice(-4)
    expect(added[0]).toMatchObject({ component: 'Tiles', tiles: [{ label: 'Incident', type: 'incident' }] })
    expect(added[1]).toMatchObject({ component: 'RecordList', type: 'incident', columns: ['summary'] })
    expect(added.map((part) => part.component)).toEqual(['Tiles', 'RecordList', 'Text', 'Heading'])
    expect(rootChildren(message)).toEqual(['counts', 'open', 'intro', ...added.map((part) => part.id)])
    expect(new Set(ids(message)).size).toBe(ids(message).length)
    ids(message).forEach((id) => expect(id).toMatch(ID_GRAMMAR))
    expect(partsOf(DOCUMENT)).toHaveLength(4)
  })

  it('refuses when root is full or the page has 40 parts', () => {
    const full = deepFreeze(messageOf([
      { id: 'root', component: 'Columns', children: ['a', 'b', 'c', 'd'] },
      ...['a', 'b', 'c', 'd'].map((id) => ({ id, component: 'Text', text: id })),
    ]))
    expect(addRefusal(full)).toBe(NO_PLACE_TO_ADD)
    expect(addPart(full, { kind: 'Text' })).toEqual({ message: full, refused: NO_PLACE_TO_ADD })
    const many = deepFreeze(messageOf([
      { id: 'root', component: 'Stack', children: ['t0'] },
      ...Array.from({ length: 39 }, (_, index) => ({ id: `t${index}`, component: 'Text', text: 'x' })),
    ]))
    expect(addPart(many, { kind: 'Text' })).toEqual({ message: many, refused: TOO_MANY_COMPONENTS })
    expect(addRefusal(frozen())).toBeNull()
  })
})

describe('newComponentId', () => {
  it('fits the catalogue’s grammar and is new', () => {
    const message = frozen()
    expect(newComponentId(message, 'intro')).toBe('intro_2')
    expect(newComponentId(message, 'heading')).toBe('heading')
    expect(newComponentId(message, 'list-Weird Type_9!')).toMatch(ID_GRAMMAR)
    expect(newComponentId(message, '9lives')).toMatch(ID_GRAMMAR)
    expect(newComponentId(message, 'x'.repeat(60)).length).toBeLessThanOrEqual(32)
  })
})
