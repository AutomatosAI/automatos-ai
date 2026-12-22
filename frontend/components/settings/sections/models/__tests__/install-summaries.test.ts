/**
 * PRD-315 1.1, D1 — the lines the install's closed cards show, and the group's own, worked out from the rows and the
 * keys: what each holds now, what is missing, and what did not load.
 */
import { describe, expect, it } from 'vitest'

import type { ProviderRegistry, ProviderSpec } from '@/hooks/use-provider-registry'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  COHERE_KEY_FAILED, COHERE_KEY_SET, INSTALL_KEYS_FAILED, INSTALL_LOADING, INSTALL_ROWS_FAILED, INSTALL_ROW_MISSING,
} from '../copy'
import { rowOf, storedValue } from '../install-rows'
import type { ModelCategory } from '../install-rows'
import { installKeysSummary, installSummary, rerankSummary, tierSummary } from '../install-summaries'
import type { InstallRowsRead } from '../use-install-models'

/** What each category's rows hold; a card reads only a row's key and its value. */
const VALUES: Readonly<Record<ModelCategory, Readonly<Record<string, string>>>> = {
  orchestrator_llm: { provider: 'openai', model: 'model-a', temperature: '0.7', max_tokens: '4096' },
  system_llm: { provider: 'openai', model: 'model-b', temperature: '0.7', max_tokens: '4096' },
  embeddings: { provider: 'openai', model: 'embed-a', dimensions: '1536', rerank_enabled: 'true', rerank_model: 'rerank-a' },
}

function rowsOf(category: ModelCategory): SystemSetting[] {
  return Object.entries(VALUES[category]).map(([key, value]) => ({ category, key, value, default_value: value }) as SystemSetting)
}

const PROVIDERS = {
  providers: ['openai', 'anthropic', 'azure', 'bedrock', 'cohere'].map((slug) => ({ slug, platform_key: true }) as ProviderSpec),
} as ProviderRegistry

const ROWS: InstallRowsRead = {
  state: 'ready',
  rows: { orchestrator_llm: rowsOf('orchestrator_llm'), system_llm: rowsOf('system_llm'), embeddings: rowsOf('embeddings') },
}
const NO_KEYS = {}
const HELD = { openai: { configured: true }, cohere: { configured: true }, bedrock: { configured: false } }

describe('a tier’s closed card', () => {
  it('says the provider, the model and one more value', () => {
    expect(tierSummary('system_llm', rowsOf('system_llm'), storedValue)).toBe('openai · model-b · Temperature 0.7')
    expect(tierSummary('embeddings', rowsOf('embeddings'), storedValue)).toBe('openai · embed-a · Vector size 1536')
  })

  it('says a value typed and not saved yet', () => {
    const typed = (row: SystemSetting) => (row.key === 'temperature' ? '0.2' : storedValue(row))
    expect(tierSummary('system_llm', rowsOf('system_llm'), typed)).toBe('openai · model-b · Temperature 0.2')
  })

  it('says when the install has no rows for it', () => {
    expect(tierSummary('embeddings', [], storedValue)).toBe(INSTALL_ROW_MISSING)
  })
})

describe('the reranking card', () => {
  const base = { rows: rowsOf('embeddings'), valueOf: storedValue, installKeys: HELD, installKeysFailed: false }

  it('says the switch, the model and the key', () => {
    expect(rerankSummary(base)).toBe(`On · rerank-a · ${COHERE_KEY_SET}`)
  })

  it('says it is off, and when the key could not be read', () => {
    const off = base.rows.map((row) => (row === rowOf(base.rows, 'rerank_enabled') ? { ...row, value: 'false' } : row))
    expect(rerankSummary({ ...base, rows: off, installKeysFailed: true })).toBe(`Off · rerank-a · ${COHERE_KEY_FAILED}`)
  })
})

describe('the install’s keys and the group around the cards', () => {
  it('count the keys set, without Cohere’s, which is under Reranking', () => {
    expect(installKeysSummary(PROVIDERS, HELD, false)).toBe('1 of 4 set')
    expect(installKeysSummary(PROVIDERS, NO_KEYS, true)).toBe(INSTALL_KEYS_FAILED)
  })

  it('the group says the model Auto starts on and the keys set', () => {
    const facts = { rows: ROWS, registry: PROVIDERS, installKeys: HELD, installKeysFailed: false }
    expect(installSummary(facts)).toBe('Auto starts on model-a · 1 of 4 provider keys set')
    expect(installSummary({ ...facts, installKeysFailed: true })).toBe(`Auto starts on model-a · ${INSTALL_KEYS_FAILED}`)
  })

  it('the group says when the rows are being read, or did not load', () => {
    const facts = { registry: PROVIDERS, installKeys: HELD, installKeysFailed: false }
    expect(installSummary({ ...facts, rows: { state: 'loading' } })).toBe(INSTALL_LOADING)
    expect(installSummary({ ...facts, rows: { state: 'failed', retry: () => undefined } })).toBe(INSTALL_ROWS_FAILED)
  })
})
