/**
 * PRD-287 US-302 — the model popup's data layer: the request it sends, its paging, the groups it
 * draws, the stored model it finds, the facts it words and who may add a key.
 */
import { describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
}))

import { CATALOG_PATH, catalogPath, nextOffset } from '../catalog-query'
import { groupModels } from '../group-models'
import { abilityFacts, priceText, servedByAnother, sizeText } from '../model-facts'
import { NO_FILTERS } from '../model-types'
import { currentFrom } from '../use-current-model'
import { keyPermission } from '../use-key-permission'
import { ANTHROPIC, OPENAI_CLOSED, answer, model } from './model-fixtures'

function params(path: string): URLSearchParams {
  return new URL(path, 'http://core.test').searchParams
}

describe('catalogPath: search, filters and paging go to the server', () => {
  it('sends the purpose, the term, each filter and the page', () => {
    const path = catalogPath({
      purpose: 'agent', search: ' sonnet ', includeNoTools: true, offset: 60, limit: 60,
      filters: { accepts: 'image', can: 'reasoning', whoPays: 'credits', callableOnly: true },
    })
    expect(path.startsWith(`${CATALOG_PATH}?`)).toBe(true)
    const sent = params(path)
    expect(sent.get('purpose')).toBe('agent')
    expect(sent.get('search')).toBe('sonnet')
    expect(sent.get('accepts')).toBe('image')
    expect(sent.get('can')).toBe('reasoning')
    expect(sent.get('who_pays')).toBe('credits')
    expect(sent.get('callable_only')).toBe('true')
    expect(sent.get('include_no_tools')).toBe('true')
    expect(sent.get('offset')).toBe('60')
    expect(sent.get('limit')).toBe('60')
  })

  it('sends nothing for an empty term or a filter left empty', () => {
    const sent = params(catalogPath({
      purpose: 'list', search: '  ', filters: NO_FILTERS, includeNoTools: false, offset: 0, limit: 60,
    }))
    for (const name of ['search', 'accepts', 'can', 'who_pays', 'callable_only', 'include_no_tools', 'provider']) {
      expect(sent.has(name), name).toBe(false)
    }
  })
})

describe('nextOffset: sixty at a time, more on request', () => {
  const sixty = Array.from({ length: 60 }, (_, index) => model({ model_id: `m-${index}` }))

  it('asks from the number loaded while the answer counts more', () => {
    expect(nextOffset([answer(sixty, [ANTHROPIC], 130)])).toBe(60)
    expect(nextOffset([answer(sixty, [ANTHROPIC], 130), answer(sixty, [ANTHROPIC], 130)])).toBe(120)
  })

  it('stops when every model is loaded, or a page came back empty', () => {
    expect(nextOffset([answer(sixty, [ANTHROPIC], 60)])).toBeUndefined()
    expect(nextOffset([answer([], [ANTHROPIC], 130)])).toBeUndefined()
  })
})

describe('groupModels', () => {
  const haiku = model({ model_id: 'claude-haiku' })
  const sonnet = model({ model_id: 'claude-sonnet', is_suggested: true })
  const gpt = model({
    model_id: 'gpt-x', serving_provider: 'openai', serving_provider_label: 'OpenAI', callable: false, who_pays: null,
  })

  it('draws callable providers first and closed ones last, the suggested model first in its group', () => {
    const groups = groupModels([gpt, haiku, sonnet], [OPENAI_CLOSED, ANTHROPIC], false)
    expect(groups.map((entry) => entry.provider)).toEqual(['anthropic', 'openai'])
    expect(groups[0].models.map((entry) => entry.model_id)).toEqual(['claude-sonnet', 'claude-haiku'])
    expect(groups[1].callable).toBe(false)
  })

  it('keeps a closed provider with no model on the page, unless a search or filter narrowed the list', () => {
    expect(groupModels([haiku], [ANTHROPIC, OPENAI_CLOSED], false).map((entry) => entry.provider))
      .toEqual(['anthropic', 'openai'])
    expect(groupModels([haiku], [ANTHROPIC, OPENAI_CLOSED], true).map((entry) => entry.provider))
      .toEqual(['anthropic'])
  })

  it('counts what was found while narrowed, and says how many of a provider are not loaded yet', () => {
    const [anthropic] = groupModels([haiku], [{ ...ANTHROPIC, model_count: 30 }], false)
    expect(anthropic).toMatchObject({ count: 30, unloaded: 29 })
    expect(groupModels([haiku], [{ ...ANTHROPIC, model_count: 30 }], true)[0]).toMatchObject({ count: 1, unloaded: 0 })
  })

  it('groups by the models alone under the install lock, with nothing closed', () => {
    const groups = groupModels([haiku, sonnet], null, false)
    expect(groups).toHaveLength(1)
    expect(groups[0]).toMatchObject({ provider: 'anthropic', label: 'Anthropic', callable: true, info: null })
  })
})

describe('currentFrom: the stored model in the answer', () => {
  it('finds the exact id with its provider group', () => {
    const found = currentFrom(answer([model({ model_id: 'claude-sonnet-x' }), model({ model_id: 'claude-sonnet' })], [ANTHROPIC]), 'claude-sonnet')
    expect(found).toMatchObject({ status: 'found', locked: false, group: { provider: 'anthropic' } })
    expect(found.status === 'found' && found.model.model_id).toBe('claude-sonnet')
  })

  it('is missing when the catalogue no longer lists it, and says whether the install lock is on', () => {
    expect(currentFrom(answer([], [ANTHROPIC]), 'old-model')).toEqual({ status: 'missing', locked: false })
    expect(currentFrom(answer([], null), 'old-model')).toEqual({ status: 'missing', locked: true })
  })

  it('is not called missing when the answer did not hold every match', () => {
    const others = [model({ model_id: 'claude-sonnet-x' })]
    expect(currentFrom(answer(others, [ANTHROPIC], 250), 'claude-sonnet')).toEqual({ status: 'failed' })
  })
})

describe('the facts (D7)', () => {
  it('names the serving provider only when it is not the maker', () => {
    expect(servedByAnother(model({ model_id: 'a' }))).toBe(false)
    expect(servedByAnother(model({ model_id: 'a', provider: 'anthropic', serving_provider: 'openrouter' }))).toBe(true)
  })

  it('says "Not published" for a size or price the catalogue does not hold, and "Not known" for a fact', () => {
    const bare = model({ model_id: 'a', context_window: 0, price_known: false, supports_reasoning: null })
    expect(sizeText(bare)).toBe('Not published')
    expect(priceText(bare)).toBe('Not published')
    expect(abilityFacts(bare)).toContainEqual(['Reasoning', 'Not known'])
    expect(priceText(model({ model_id: 'a' }))).toBe('$3 in, $15 out, per million tokens')
  })
})

describe('keyPermission: who may add a key from the popup', () => {
  it('is unknown while the workspace or the registry loads', () => {
    expect(keyPermission('owner', true, true)).toBe('unknown')
    expect(keyPermission('owner', false, null)).toBe('unknown')
  })

  it('is yes for an owner or admin and no for anyone else', () => {
    expect(keyPermission('owner', false, true)).toBe('yes')
    expect(keyPermission('admin', false, true)).toBe('yes')
    expect(keyPermission('editor', false, true)).toBe('no')
    expect(keyPermission(undefined, false, true)).toBe('no')
  })

  it('offers nobody a key where the install keeps keys to itself', () => {
    expect(keyPermission('owner', false, false)).toBe('install')
    expect(keyPermission('owner', true, false)).toBe('install')
  })
})
