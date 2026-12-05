/**
 * PRD-293 §4.3 (US-305) — every link into Settings opens its section's own address,
 * `/settings/<section>`, built by `settingsSectionHref`, with the parameters and the anchor it
 * carried under the old `?tab=` form.
 */
import { describe, expect, it } from 'vitest'

import {
  MODELS_LIMIT_ANCHOR,
  SETTINGS_MODELS_LIMIT_PATH,
  SETTINGS_MODELS_PATH,
  settingsModelPath,
  settingsProviderBlockPath,
} from '../models-links'
import { NOTIFICATION_SETTINGS_HREF } from '@/components/agents/page/tabs/heartbeat/heartbeat-copy'
import { SETTINGS_HREF as KEY_CARD_SETTINGS_HREF } from '@/components/models/key-card/key-card-copy'
import { TOP_UP_HREF } from '@/components/onboarding/trial-exhausted-banner'
import { WIDGET_KEY_HREF } from '@/components/settings/WidgetSdkTab'
import { CHANNELS_SETTINGS_HREF } from '@/components/sites/CallbackPanel'

describe('Settings → Models links', () => {
  it('opens Models at /settings/models', () => {
    expect(SETTINGS_MODELS_PATH).toBe('/settings/models')
  })

  it('names a model as ?model=<key>, the key encoded as one value', () => {
    expect(settingsModelPath('anthropic:claude-opus')).toBe('/settings/models?model=anthropic%3Aclaude-opus')
    const target = settingsModelPath('x&tab=billing#y')
    expect(target.split('?')[0]).toBe('/settings/models')
    expect(new URLSearchParams(target.split('?')[1]).getAll('model')).toEqual(['x&tab=billing#y'])
  })

  it('keeps the limit anchor', () => {
    expect(SETTINGS_MODELS_LIMIT_PATH).toBe(`/settings/models#${MODELS_LIMIT_ANCHOR}`)
  })

  it("keeps a provider's block anchor", () => {
    expect(settingsProviderBlockPath('openai')).toBe('/settings/models#model-provider-openai')
  })
})

describe('the other links into Settings', () => {
  it.each([
    ['the trial banner\'s Top up', TOP_UP_HREF, '/settings/billing'],
    ['the agent heartbeat\'s notification preferences', NOTIFICATION_SETTINGS_HREF, '/settings/notifications'],
    ['the key card\'s Settings link', KEY_CARD_SETTINGS_HREF, '/settings/models'],
    ['the widget\'s public key', WIDGET_KEY_HREF, '/settings/api-keys'],
    ['a site callback\'s channel', CHANNELS_SETTINGS_HREF, '/settings/channels'],
  ])('%s opens %s', (_name, href, expected) => {
    expect(href).toBe(expected)
  })
})
