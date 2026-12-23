/** PRD-315 6.7 — what each closed card of the Brand kit page says, and which cards hold a change not saved yet. */
import { describe, expect, it, vi } from 'vitest'

// The form's module reaches the backend only through apiClient.
vi.mock('@/lib/api-client', () => {
  const apiClient = { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn(), getAuthHeaders: vi.fn(async () => ({})), getBaseUrl: vi.fn(() => '') }
  return { apiClient, default: apiClient }
})

import { unsavedKitCards } from '../brand-kit-card-ids'
import {
  coloursLine, companyLine, fontName, fontsLine, identityLine, localeLine, referencesLine, spacingLine, voiceLine,
} from '../brand-kit-summaries'
import { withRole } from '../use-brand-palette'
import { designKit } from './brand-kit-design-kit'

describe('the one line of each card', () => {
  it('names the brand and the logos it has', () => {
    expect(identityLine(designKit())).toBe('Harbourline · Coffee by the water · No logo yet')
    const logos = { logo_path: 'w1/logo.png', logo_mark_url: 'https://acme.test/mark.png', logo_dark_path: 'w1/dark.png' }
    expect(identityLine(designKit({ name: '', tagline: '', ...logos }))).toBe('No name yet · Logo, logo mark and dark logo')
  })

  it('counts the brand colours and the roles set by hand', () => {
    expect(coloursLine(designKit())).toBe('3 brand colours · 1 of 9 roles set by you')
    expect(coloursLine(designKit({ palette_source: {} }))).toBe('3 brand colours · every role follows them')
    expect(coloursLine(designKit({ palette: undefined }))).toBe('3 brand colours')
  })

  it('names the fonts without their fallbacks', () => {
    expect(fontName('"Brand Serif", Georgia, serif')).toBe('Brand Serif')
    expect(fontsLine(designKit())).toBe('Brand Serif for headings, Inter for text')
    expect(fontsLine(designKit({ heading_font: '' }))).toBe('Inter')
    expect(fontsLine(designKit({ font_family: '', heading_font: '' }))).toBe('The default font')
  })

  it('says the contact, the voice, the spacing and the locale', () => {
    expect(companyLine(designKit())).toBe('Harbourline Ltd · harbourline.co')
    expect(companyLine(designKit({ company: { name: '', address: '', email: '', phone: '', website: '' } }))).toBe('Nothing filled in yet')
    expect(voiceLine(designKit())).toBe('No tone words yet')
    expect(voiceLine(designKit({ social_handles: { linkedin: '' }, voice: { tone: [], banned_phrases: ['synergy', 'leverage'], sign_off: 'Sam' } })))
      .toBe('No tone words yet · 2 phrases never used · Signed Sam · No handles yet')
    expect(spacingLine(designKit())).toBe('4 pt grid · 18 mm margins · 16 mm letterhead logo')
    expect(localeLine(designKit())).toBe('No country · No currency · 6 October 2026')
    expect(localeLine(designKit({ country: 'US', date_style: '' }))).toBe('United States · USD · October 6, 2026')
  })

  it('says how many references there are and whether Auto has read them', () => {
    const reference = { id: 'r1', note: '', stance: 'like' as const, content_type: 'image/png', bytes: 1, created_at: '2026-10-03T09:00:00Z', url: '/r1' }
    const style = { references: [], profile: null, send_liked: true, limits: { references: 24, bytes: 1 } }
    expect(referencesLine(style)).toBe('None yet')
    expect(referencesLine({ ...style, references: [reference] })).toBe('1 image · Not read by Auto yet')
  })
})

describe('the cards with a change not saved yet', () => {
  it('are the ones whose fields differ from the stored kit, in the page order', () => {
    const stored = designKit()
    expect(unsavedKitCards(stored, stored)).toEqual([])
    expect(unsavedKitCards({ ...stored, currency: 'GBP', name: 'Harbour' }, stored)).toEqual(['identity', 'locale'])
    expect(unsavedKitCards(withRole(stored, 'heading', '#0b2545'), stored)).toEqual(['colours'])
    expect(unsavedKitCards({ ...stored, company: { ...stored.company, phone: '1' } }, stored)).toEqual(['company'])
  })

  it('do not include a stored file, which is kept as it is uploaded', () => {
    const stored = designKit()
    expect(unsavedKitCards({ ...stored, logo_path: 'w1/logo.png', logo_dark_path: 'w1/dark.png' }, stored)).toEqual([])
  })
})
