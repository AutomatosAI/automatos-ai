import { describe, expect, it } from 'vitest'

import type { PageDocument } from '@/lib/described-pages/types'
import { addComponent, moveChild, newComponentId, outline, removeComponent } from '../document-tree'
import { DOCUMENT, deepFreeze } from './page-fixtures'

const frozen = (): PageDocument => deepFreeze(structuredClone(DOCUMENT))
const rootChildren = (doc: PageDocument) => (doc.components[0] as { children: string[] }).children
const ID_GRAMMAR = /^[a-z][a-z0-9-]{0,31}$/

const NESTED: PageDocument = deepFreeze({
  format: 'automatos-page/v1',
  components: [
    { id: 'root', component: 'Stack', children: ['cols', 'tail'] },
    { id: 'cols', component: 'Columns', children: ['a', 'b'] },
    { id: 'a', component: 'Text', text: 'A' },
    { id: 'b', component: 'Text', text: 'B' },
    { id: 'tail', component: 'Text', text: 'T' },
  ],
} as PageDocument)

describe('outline', () => {
  it('lists the parts depth first with what each may do', () => {
    const rows = outline(NESTED)
    expect(rows.map((r) => [r.component.id, r.depth])).toEqual([['root', 0], ['cols', 1], ['a', 2], ['b', 2], ['tail', 1]])
    expect(rows[0].canRemove).toBe(false)
    expect(rows[1]).toMatchObject({ canMoveUp: false, canMoveDown: true })
  })
})

describe('moveChild', () => {
  it('moves a part up and down in a new document', () => {
    const doc = frozen()
    expect(rootChildren(moveChild(doc, 'open', 'up'))).toEqual(['open', 'counts', 'intro'])
    expect(rootChildren(moveChild(doc, 'open', 'down'))).toEqual(['counts', 'intro', 'open'])
    expect(rootChildren(doc)).toEqual(['counts', 'open', 'intro'])
  })

  it('stays put at the ends', () => {
    const doc = frozen()
    expect(moveChild(doc, 'counts', 'up')).toBe(doc)
    expect(moveChild(doc, 'intro', 'down')).toBe(doc)
    expect(moveChild(doc, 'root', 'up')).toBe(doc)
  })
})

describe('removeComponent', () => {
  it('removes a part and its id from its parent', () => {
    const result = removeComponent(frozen(), 'open')
    expect(result.ok && result.document.components.map((c) => c.id)).toEqual(['root', 'counts', 'intro'])
    expect(result.ok && rootChildren(result.document)).toEqual(['counts', 'intro'])
  })

  it('takes a container’s children with it', () => {
    const result = removeComponent(NESTED, 'cols')
    expect(result.ok && result.document.components.map((c) => c.id)).toEqual(['root', 'tail'])
  })

  it('refuses root, and a part a container needs', () => {
    expect(removeComponent(NESTED, 'root')).toMatchObject({ ok: false })
    const columns = removeComponent(NESTED, 'a')
    expect(columns.ok).toBe(false)
    expect(!columns.ok && columns.reason).toContain('at least 2')
    const single = deepFreeze({
      format: 'automatos-page/v1',
      components: [
        { id: 'root', component: 'Stack', children: ['t'] },
        { id: 't', component: 'Text', text: 'x' },
      ],
    } as PageDocument)
    expect(removeComponent(single, 't').ok).toBe(false)
    expect(removeComponent(NESTED, 'nope').ok).toBe(false)
  })
})

describe('addComponent', () => {
  it('adds a Tiles with one tile, a list with the title field, a Text and a Heading under root', () => {
    let doc = frozen()
    const steps = [
      { kind: 'Tiles', type: 'incident', label: 'Incident' },
      { kind: 'RecordList', type: 'incident', titleField: 'summary' },
      { kind: 'Text' },
      { kind: 'Heading' },
    ] as const
    for (const spec of steps) {
      const result = addComponent(doc, spec)
      expect(result.ok).toBe(true)
      if (result.ok) doc = result.document
    }
    const added = doc.components.slice(-4)
    expect(added[0]).toMatchObject({ component: 'Tiles', tiles: [{ label: 'Incident', type: 'incident' }] })
    expect(added[1]).toMatchObject({ component: 'RecordList', type: 'incident', columns: ['summary'] })
    expect(added.map((c) => c.component)).toEqual(['Tiles', 'RecordList', 'Text', 'Heading'])
    expect(rootChildren(doc).slice(-4)).toEqual(added.map((c) => c.id))
    const ids = doc.components.map((c) => c.id)
    expect(new Set(ids).size).toBe(ids.length)
    ids.forEach((id) => expect(id).toMatch(ID_GRAMMAR))
    expect(DOCUMENT.components.length).toBe(4)
  })

  it('refuses when root is full or the page has 40 parts', () => {
    const full = deepFreeze({
      format: 'automatos-page/v1',
      components: [
        { id: 'root', component: 'Columns', children: ['a', 'b', 'c'] },
        ...['a', 'b', 'c'].map((id) => ({ id, component: 'Text', text: id })),
      ],
    } as PageDocument)
    expect(addComponent(full, { kind: 'Text' }).ok).toBe(false)
    const many = deepFreeze({
      format: 'automatos-page/v1',
      components: [
        { id: 'root', component: 'Stack', children: ['t0'] },
        ...Array.from({ length: 39 }, (_, i) => ({ id: `t${i}`, component: 'Text', text: 'x' })),
      ],
    } as PageDocument)
    expect(addComponent(many, { kind: 'Text' }).ok).toBe(false)
  })
})

describe('newComponentId', () => {
  it('fits the grammar and is new', () => {
    const doc = frozen()
    expect(newComponentId(doc, 'intro')).toBe('intro-2')
    expect(newComponentId(doc, 'list-Weird Type_9!')).toMatch(ID_GRAMMAR)
    expect(newComponentId(doc, '9lives')).toMatch(ID_GRAMMAR)
    expect(newComponentId(doc, 'x'.repeat(60)).length).toBeLessThanOrEqual(32)
  })
})
