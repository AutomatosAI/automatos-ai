/**
 * PRD-288 §10.4 — the registry of built-in pages: the committed one ships none, and the map the
 * generated one builds holds every page of every `ee/<folder>/pages.ts` by `<module id>/<page id>`,
 * refusing an id outside its grammar, a page that is not a lazy import, and one module named twice.
 */
import type { ComponentType } from 'react'
import { describe, expect, it } from 'vitest'

import { builtInPageKey, builtInPageMap, type BuiltInPagesSource, type BuiltInScreenLoader } from '../built-in-page-map'
import { BUILT_IN_PAGES, builtInScreen } from '../built-in-pages'

const Screen: ComponentType = () => null
const load: BuiltInScreenLoader = () => Promise.resolve({ default: Screen })

function source(moduleId: string, pageIds: readonly string[]): BuiltInPagesSource {
  return { MODULE_ID: moduleId, PAGES: Object.fromEntries(pageIds.map((pageId) => [pageId, load])) }
}

describe('PRD-288 §10.4 — the registry this build holds', () => {
  it('ships no built-in page, so every lookup answers null', () => {
    expect(BUILT_IN_PAGES.size).toBe(0)
    expect(builtInScreen('automatos.example', 'overview')).toBeNull()
  })
})

describe('PRD-288 §10.4 — building the map from the pages files', () => {
  it('holds every page of every module by <module id>/<page id>', () => {
    const map = builtInPageMap([source('automatos.example', ['overview', 'incident']), source('acme.maps', ['map'])])
    expect([...map.keys()]).toEqual(['automatos.example/overview', 'automatos.example/incident', 'acme.maps/map'])
    expect(map.get(builtInPageKey('acme.maps', 'map'))).toBe(load)
    expect(builtInPageMap([]).size).toBe(0)
  })

  it.each([
    ['a module id with no slug', source('automatos', ['overview']), 'automatos'],
    ['a module id with a capital', source('Automatos.example', ['overview']), 'Automatos.example'],
    ['a slug ending in a hyphen', source('automatos.example-', ['overview']), 'automatos.example-'],
    ['a slug with two hyphens in a row', source('acme.a--b', ['overview']), 'acme.a--b'],
    ['a page id with a slash', source('automatos.example', ['a/b']), 'a/b'],
    ['a page id starting with a digit', source('automatos.example', ['1st']), '1st'],
    ['a page id of 33 characters', source('automatos.example', [`a${'b'.repeat(32)}`]), 'abbb'],
  ])('refuses %s, naming it', (_label, bad, named) => {
    expect(() => builtInPageMap([bad])).toThrow(named)
  })

  it('takes a slug with a single hyphen', () => {
    expect([...builtInPageMap([source('acme.a-b', ['overview'])]).keys()]).toEqual(['acme.a-b/overview'])
  })

  it('refuses a page that is not a lazy import, and a pages file with no PAGES', () => {
    const notALoader = { MODULE_ID: 'automatos.example', PAGES: { overview: 'overview' } } as unknown as BuiltInPagesSource
    const noPages = { MODULE_ID: 'automatos.example' } as unknown as BuiltInPagesSource
    expect(() => builtInPageMap([notALoader])).toThrow('automatos.example/overview is not a lazy import')
    expect(() => builtInPageMap([noPages])).toThrow('automatos.example exports no PAGES record')
  })

  it('refuses two pages files that name one module', () => {
    expect(() => builtInPageMap([source('automatos.example', ['a']), source('automatos.example', ['b'])])).toThrow(
      'two pages files name the module automatos.example',
    )
  })
})
