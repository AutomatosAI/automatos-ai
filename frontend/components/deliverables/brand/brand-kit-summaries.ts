/** PRD-315 6.7 — what each closed card of the Brand kit page says: its values in one line. */
import type { BrandKit } from '@/components/documents/blocks/types'
import { joinWords } from '@/components/shared/page/page-copy'
import type { BrandStyleResponse } from '@/lib/brand-style-types'
import { SAMPLE_DATE, dateStyleOf, formatDateStyle } from './brand-kit-locale'
import { countryLocale, countryName } from './country-locale'
import { PALETTE_ROLES } from './save-errors'

type Part = string | false | null | undefined

function line(parts: readonly Part[]): string {
  return parts.filter(Boolean).join(' · ')
}

export function counted(count: number, one: string): string {
  return `${count} ${count === 1 ? one : `${one}s`}`
}

function sentence(words: string): string {
  return words.charAt(0).toUpperCase() + words.slice(1)
}

/** The first font of a CSS list, without its quotes: `"Brand Display", serif` is Brand Display. */
export function fontName(stack: string): string {
  return stack.split(',')[0].trim().replace(/^["']|["']$/g, '')
}

export function identityLine(kit: BrandKit): string {
  const logos = [
    (kit.logo_path || kit.logo_url) && 'logo',
    (kit.logo_mark_path || kit.logo_mark_url) && 'logo mark',
    kit.logo_dark_path && 'dark logo',
    kit.logo_mono_path && 'one-colour logo',
  ].filter((logo): logo is string => Boolean(logo))
  return line([kit.name || 'No name yet', kit.tagline, logos.length > 0 ? sentence(joinWords(logos)) : 'No logo yet'])
}

/** The kit's own three colours; every role not set follows them. */
export function brandColours(kit: BrandKit): string[] {
  return [kit.primary_color, kit.secondary_color, kit.text_color].filter(Boolean)
}

export function coloursLine(kit: BrandKit): string {
  const set = PALETTE_ROLES.filter((role) => kit.palette_source?.[role] === 'set').length
  return line([
    counted(brandColours(kit).length, 'brand colour'),
    kit.palette && (set > 0 ? `${set} of ${PALETTE_ROLES.length} roles set by you` : 'every role follows them'),
  ])
}

export function fontsLine(kit: BrandKit): string {
  const body = fontName(kit.font_family)
  const heading = fontName(kit.heading_font)
  const fonts = heading && heading !== body ? `${heading} for headings, ${body || 'the default font'} for text` : body || 'The default font'
  return line([fonts, kit.font_files.length > 0 && counted(kit.font_files.length, 'font file')])
}

export function companyLine({ company }: BrandKit): string {
  return line([company.name, company.website, company.email, company.phone, company.address]) || 'Nothing filled in yet'
}

export function voiceLine(kit: BrandKit): string {
  const { tone, banned_phrases: banned, sign_off: signOff } = kit.voice
  const handles = Object.values(kit.social_handles ?? {}).filter((handle) => handle.trim() !== '').length
  return line([
    tone.length > 0 ? sentence(tone.map(({ word }) => word).join(', ')) : 'No tone words yet',
    banned.length > 0 && `${counted(banned.length, 'phrase')} never used`,
    signOff && `Signed ${signOff}`,
    kit.social_handles && (handles > 0 ? counted(handles, 'handle') : 'No handles yet'),
  ])
}

export function spacingLine(kit: BrandKit): string {
  return line([
    kit.spacing_unit_pt !== undefined && `${kit.spacing_unit_pt} pt grid`,
    kit.page_margin_mm !== undefined && `${kit.page_margin_mm} mm margins`,
    kit.logo_rules && `${kit.logo_rules.letterhead_mm} mm letterhead logo`,
  ])
}

export function localeLine(kit: BrandKit): string {
  const currency = kit.currency || countryLocale(kit.country)?.currency
  return line([
    kit.country ? countryName(kit.country) : 'No country',
    currency || 'No currency',
    formatDateStyle(SAMPLE_DATE, dateStyleOf(kit)),
  ])
}

/** What the kit holds of the style references, and whether Auto has read them. */
export function referencesLine(style: BrandStyleResponse): string {
  if (style.references.length === 0) return 'None yet'
  return line([counted(style.references.length, 'image'), style.profile ? 'Read by Auto' : 'Not read by Auto yet'])
}
