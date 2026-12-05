/**
 * PRD-293 US-213 and US-208 — the edition and attention reads, checked where they enter the browser
 * (lib/settings/overview.ts): an edition answer off its shape is refused whole, an attention entry off its
 * shape is left out, and each read goes through apiClient to its route.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { get: api.get } }))

import {
  SETTINGS_ATTENTION_PATH,
  SETTINGS_EDITION_PATH,
  SETTINGS_EDITION_REFUSED,
  getSettingsAttention,
  getSettingsEdition,
  parseSettingsAttention,
  parseSettingsEdition,
} from '../overview'

const LOCAL_ANSWER = {
  edition: 'local', sign_in: 'none', billing: false, session_mode: true, cloud_sync: true,
  profile_editable: true, multi_person: false, developer: false,
}

afterEach(() => api.get.mockReset())

describe('parseSettingsEdition', () => {
  it('reads the server’s answer as served', () => {
    expect(parseSettingsEdition(LOCAL_ANSWER)).toEqual({
      edition: 'local', signIn: 'none', billing: false, sessionMode: true, cloudSync: true,
      profileEditable: true, multiPerson: false, developer: false,
    })
  })

  it('refuses an answer with a field missing or of the wrong kind', () => {
    expect(parseSettingsEdition({ ...LOCAL_ANSWER, billing: 'false' })).toBeNull()
    expect(parseSettingsEdition({ ...LOCAL_ANSWER, sign_in: 'password' })).toBeNull()
    const withoutDeveloper = Object.fromEntries(Object.entries(LOCAL_ANSWER).filter(([key]) => key !== 'developer'))
    expect(parseSettingsEdition(withoutDeveloper)).toBeNull()
    expect(parseSettingsEdition(null)).toBeNull()
    expect(parseSettingsEdition([LOCAL_ANSWER])).toBeNull()
  })
})

describe('parseSettingsAttention', () => {
  it('reads each entry and leaves out one off its shape', () => {
    const answer = {
      sections: [
        { section: 'models', word: 'No key', detail: 'Auto’s model has no key to run with.' },
        { section: 'channels', word: 'Not connected' },
        { section: '', word: 'No key', detail: 'x' },
        { word: 'No key' },
        'models',
      ],
    }
    expect(parseSettingsAttention(answer)).toEqual([
      { section: 'models', word: 'No key', detail: 'Auto’s model has no key to run with.' },
      { section: 'channels', word: 'Not connected', detail: '' },
    ])
  })

  it('reads an answer off its shape as nothing needing attention', () => {
    expect(parseSettingsAttention({ sections: 'models' })).toEqual([])
    expect(parseSettingsAttention(undefined)).toEqual([])
  })
})

describe('the reads', () => {
  it('asks GET /api/settings/edition and throws when the answer cannot be read', async () => {
    api.get.mockResolvedValueOnce(LOCAL_ANSWER)
    await expect(getSettingsEdition()).resolves.toMatchObject({ edition: 'local', sessionMode: true })
    expect(api.get).toHaveBeenCalledWith(SETTINGS_EDITION_PATH)
    expect(SETTINGS_EDITION_PATH).toBe('/api/settings/edition')

    api.get.mockResolvedValueOnce({ edition: 'local' })
    await expect(getSettingsEdition()).rejects.toThrow(SETTINGS_EDITION_REFUSED)
  })

  it('asks GET /api/settings/attention', async () => {
    api.get.mockResolvedValueOnce({ sections: [{ section: 'models', word: 'No key', detail: 'd' }] })
    await expect(getSettingsAttention()).resolves.toEqual([{ section: 'models', word: 'No key', detail: 'd' }])
    expect(api.get).toHaveBeenCalledWith(SETTINGS_ATTENTION_PATH)
    expect(SETTINGS_ATTENTION_PATH).toBe('/api/settings/attention')
  })
})
