/**
 * PRD-315 1.1, 1.2, 1.6 — what a provider's closed card says, whether the provider is one of the workspace's own,
 * and why it cannot be called as Settings says it: "No key yet" where nothing is saved, never "Add one in Settings",
 * and the server's own sentence where the install keeps keys to itself.
 */
import { describe, expect, it } from 'vitest'

import { NO_KEY, group } from '@/components/models/__tests__/model-fixtures'
import type { ProviderGroupInfo } from '@/components/models/model-types'
import { NO_KEY_YET, NO_OWN_KEY_YET } from '@/components/models/reason-words'
import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { ADDRESS_SAVED, ADDRESS_SAVED_NOT_USED, KEY_SAVED, KEY_SAVED_NOT_USED, KEY_STATE_WORDS, USING_WORDS } from '../copy'
import { closedLine, isYours, notCallableReason } from '../provider-facts'
import type { ProviderView } from '../provider-facts'

const KEY = { id: 1, provider: 'openai', masked_key: 'typed...alue', is_active: true } as ApiKeyOut
const ADDRESS_ONLY = { ...KEY, masked_key: '' }
const REFUSED = { code: 'key_refused', message: 'The provider refused the key.' }
const NO_CREDITS = { code: 'no_credits', message: 'This workspace has no credits left.' }

function facts(changes: Partial<ProviderGroupInfo> = {}): ProviderGroupInfo {
  return group({ provider: 'openai', label: 'OpenAI', model_count: 16, ...changes })
}

function view(changes: Partial<ProviderView> = {}): ProviderView {
  return { provider: { value: 'openai', label: 'OpenAI' }, keys: [], group: facts(), ownKeyOn: false, hasInstallKey: false, ...changes }
}

const stopped = (reason: ProviderGroupInfo['reason'], key_state: string | null = null) =>
  facts({ callable: false, who_pays: null, reason, key_state })

describe('the closed card’s line', () => {
  it.each([
    ['a provider that works', view({ keys: [KEY] }), '16 models · Your key · Key works', false],
    ['no key saved', view({ group: stopped(NO_KEY) }), `16 models · ${NO_KEY_YET}`, false],
    ['a saved key not in use', view({ keys: [KEY], group: stopped(NO_KEY) }), `16 models · ${KEY_SAVED_NOT_USED}`, true],
    ['an address saved with no key', view({ keys: [ADDRESS_ONLY], group: stopped(NO_KEY) }), `16 models · ${ADDRESS_SAVED_NOT_USED}`, true],
    ['a refused key, said once', view({ keys: [KEY], group: stopped(REFUSED, 'refused') }), `16 models · ${KEY_STATE_WORDS.refused}`, true],
    ['another reason, in the server’s words', view({ group: stopped(NO_CREDITS) }), `16 models · ${NO_CREDITS.message}`, true],
    ['no facts, on the install’s key', view({ group: null, hasInstallKey: true }), USING_WORDS.install, false],
    ['no facts and no key', view({ group: null }), NO_KEY_YET, false],
    ['no facts and a saved key: not said to be unused', view({ group: null, keys: [KEY] }), KEY_SAVED, false],
    ['no facts and only an address', view({ group: null, keys: [ADDRESS_ONLY] }), ADDRESS_SAVED, false],
  ])('%s', (_, provider, text, problem) => {
    expect(closedLine(provider, null)).toEqual({ text, problem })
  })

  it('under the install’s lock says who manages the provider the lock is on', () => {
    expect(closedLine(view({ group: null }), 'openai')).toEqual({ text: USING_WORDS.managed, problem: false })
  })

  it('under the lock on another provider says a saved key is not in use', () => {
    expect(closedLine(view({ group: null, keys: [KEY] }), 'anthropic')).toEqual({ text: KEY_SAVED_NOT_USED, problem: false })
  })
})

describe('one of the workspace’s own providers', () => {
  it.each([
    ['it can be called now', view(), null, true],
    ['its key was refused', view({ keys: [KEY], group: stopped(REFUSED, 'refused') }), null, true],
    ['the workspace has no credits left for it', view({ group: stopped(NO_CREDITS) }), null, true],
    ['it has no key', view({ group: stopped(NO_KEY) }), null, false],
    ['no facts, and the install holds a key', view({ group: null, hasInstallKey: true }), null, true],
    ['no facts and no key', view({ group: null }), null, false],
    ['the install’s lock is on it', view({ group: null }), 'openai', true],
    ['the install’s lock is on another one', view({ group: null, hasInstallKey: true }), 'anthropic', false],
  ])('%s', (_, provider, locked, yours) => {
    expect(isYours(provider, locked)).toBe(yours)
  })
})

describe('why it cannot be called, inside Settings', () => {
  it('says nothing while it can be', () => {
    expect(notCallableReason(view(), false)).toBeNull()
  })

  it('says there is no key yet, and does not send the person to Settings', () => {
    expect(notCallableReason(view({ group: stopped(NO_KEY) }), false)).toBe(NO_KEY_YET)
    expect(notCallableReason(view({ group: stopped({ code: 'own_key_only', message: 'Add your own key in Settings.' }) }), false))
      .toBe(NO_OWN_KEY_YET)
  })

  it('says a saved key is not in use, not that there is none', () => {
    expect(notCallableReason(view({ keys: [KEY], group: stopped(NO_KEY) }), false)).toBe(KEY_SAVED_NOT_USED)
  })

  it('keeps the server’s sentence where the install keeps keys to itself, and for any other reason', () => {
    const kept = { code: 'no_key', message: 'This install keeps model keys to itself. Ask the operator.' }
    expect(notCallableReason(view({ group: stopped(kept) }), true)).toBe(kept.message)
    expect(notCallableReason(view({ group: stopped(REFUSED) }), false)).toBe(REFUSED.message)
  })
})
