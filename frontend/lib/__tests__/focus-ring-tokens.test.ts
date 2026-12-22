// @vitest-environment node
/**
 * WCAG 2.2 SC 2.4.7 (Focus Visible) & SC 1.4.11 (Non-text Contrast) —
 * centralized dual-layer focus-visible ring tokens in app/globals.css
 * and focus-visible restoration on components that strip native outlines.
 */
import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

import { FRONTEND } from './class-lists'
import { cssRules } from './css-cascade'

const GLOBALS_CSS = path.join(FRONTEND, 'app/globals.css')
const NON_TEXT_CONTRAST_MIN = 3.0
const HSL_TRIPLET = /^(-?[\d.]+)\s+([\d.]+)%\s+([\d.]+)%$/
const SRGB = { threshold: 0.04045, slope: 12.92, offset: 0.055, scale: 1.055, gamma: 2.4 }
const LUMA_WEIGHTS: readonly number[] = [0.2126, 0.7152, 0.0722]
const FLARE = 0.05

const THEME_BLOCKS = [':root', '.dark', '.studio', '.studio.dark'] as const
const FOCUS_TOKENS = [
  '--focus-ring-color',
  '--focus-ring-offset-color',
  '--focus-ring-width',
  '--focus-ring-offset',
] as const

const THEMES: readonly { name: string; selectors: readonly string[] }[] = [
  { name: 'Classic Light', selectors: [':root'] },
  { name: 'Classic Dark', selectors: [':root', '.dark'] },
  { name: 'Studio Light', selectors: [':root', '.studio'] },
  { name: 'Studio Dark', selectors: [':root', '.dark', '.studio', '.studio.dark'] },
]

const SURFACES = ['background', 'card', 'secondary'] as const

const SHELL_FOCUS_SELECTORS = [
  '.studio .sh-side .sh-toggle:focus-visible',
  '.studio .sh-side .sh-item:focus-visible',
  '.studio .sh-side .sh-chev:focus-visible',
  '.studio .sh-side .sh-sub:focus-visible',
  '.studio .sh-utils .sh-icon-btn:focus-visible',
  '.studio .sh-utils .sh-profile:focus-visible',
  '.studio .sh-cmdk:focus-visible',
  ':is(.studio, .sh-chat) .sh-chat-thread-close:focus-visible',
  ':is(.studio, .cc-page, .cc-cal-root) .cc-btn:focus-visible',
  ':is(.studio, .cc-page) .cc-tab:focus-visible',
  ':is(.studio, .cc-page) .entry-card:focus-visible',
] as const

type Rgb = readonly [number, number, number]

function hslToRgb(h: number, s: number, l: number): Rgb {
  const sat = s / 100
  const light = l / 100
  const k = (n: number) => (n + h / 30) % 12
  const a = sat * Math.min(light, 1 - light)
  const channel = (n: number) => light - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))
  return [channel(0), channel(8), channel(4)]
}

function luminance(rgb: Rgb): number {
  const linear = rgb.map((c) =>
    c <= SRGB.threshold ? c / SRGB.slope : ((c + SRGB.offset) / SRGB.scale) ** SRGB.gamma,
  )
  return LUMA_WEIGHTS.reduce((sum, weight, i) => sum + weight * linear[i], 0)
}

function contrastRatio(a: Rgb, b: Rgb): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return (hi + FLARE) / (lo + FLARE)
}

function parseDeclarations(body: string): Map<string, string> {
  const map = new Map<string, string>()
  for (const part of body.split(';')) {
    const colon = part.indexOf(':')
    if (colon <= 0) continue
    map.set(part.slice(0, colon).trim(), part.slice(colon + 1).trim())
  }
  return map
}

function themeDecls(rules: ReturnType<typeof cssRules>, selectors: readonly string[]): Map<string, string> {
  const result = new Map<string, string>()
  for (const selector of selectors) {
    for (const rule of rules.filter((r) => r.selectors.includes(selector))) {
      for (const [key, value] of parseDeclarations(rule.body)) result.set(key, value)
    }
  }
  return result
}

function hslToken(decls: Map<string, string>, name: string): Rgb {
  const raw = decls.get(`--${name}`) ?? ''
  const match = HSL_TRIPLET.exec(raw)
  if (!match) throw new Error(`Missing or invalid HSL triplet for --${name}: "${raw}"`)
  return hslToRgb(Number(match[1]), Number(match[2]), Number(match[3]))
}

const css = fs.readFileSync(GLOBALS_CSS, 'utf8')
const rules = cssRules(css)

describe('Centralized dual-layer focus-visible ring tokens', () => {
  it.each(THEME_BLOCKS)('%s declares all four focus-ring custom properties', (block) => {
    const decls = themeDecls(rules, [block])
    for (const token of FOCUS_TOKENS) {
      expect(decls.get(token), `${block} ${token}`).toBeTruthy()
    }
  })

  it.each(THEMES)('$name --ring achieves >= 3.0:1 contrast on background, card, and secondary', ({ name, selectors }) => {
    const decls = themeDecls(rules, selectors)
    const ring = hslToken(decls, 'ring')
    for (const surface of SURFACES) {
      const ratio = contrastRatio(ring, hslToken(decls, surface))
      expect(ratio, `${name}: --ring on --${surface} (${ratio.toFixed(2)}:1)`).toBeGreaterThanOrEqual(
        NON_TEXT_CONTRAST_MIN,
      )
    }
  })

  it('replaces the 18% opacity Studio focus ring with a dual-layer outline + halo', () => {
    const cardFocusRules = rules.filter((r) =>
      r.selectors.includes('.studio button.glass-card:focus-visible'),
    )
    expect(cardFocusRules.length).toBeGreaterThan(0)
    const combined = cardFocusRules.map((r) => r.body).join(';')
    expect(combined).not.toContain('outline: none')
    expect(combined).not.toContain('0.18')
    expect(combined).toContain('var(--focus-ring-width)')
    expect(combined).toContain('var(--focus-ring-color)')
    expect(combined).toContain('var(--focus-ring-offset-color)')
  })

  it('defines centralized :focus-visible outline + halo rules for all Studio shell and Command Centre controls', () => {
    for (const selector of SHELL_FOCUS_SELECTORS) {
      const matching = rules.filter((r) => r.selectors.includes(selector))
      const combined = matching.map((r) => r.body).join(';')
      expect(combined, `${selector} outline`).toContain('outline:')
      expect(combined, `${selector} focus ring color`).toContain('var(--focus-ring-color)')
      expect(combined, `${selector} box-shadow halo`).toContain('var(--focus-ring-offset-color)')
    }
  })

  it('uses negative outline-offset on .cc-tab:focus-visible to avoid clipping inside overflow-x: auto', () => {
    const tabFocus = rules.filter((r) => r.selectors.includes(':is(.studio, .cc-page) .cc-tab:focus-visible'))
    const combined = tabFocus.map((r) => r.body).join(';')
    expect(combined).toContain('outline-offset: calc(-1 * var(--focus-ring-offset))')
  })

  it('restores focus-visible indicators on navigation-menu, FileList, EmailList, and report-viewer', () => {
    const checks: readonly [string, readonly string[]][] = [
      [
        'components/ui/navigation-menu.tsx',
        ['focus-visible:ring-2', 'focus-visible:ring-ring', 'focus-visible:ring-offset-2'],
      ],
      [
        'components/widgets/FileWidget/FileList.tsx',
        ['focus-visible:ring-2', 'focus-visible:ring-inset', 'focus-visible:ring-ring'],
      ],
      [
        'components/widgets/EmailWidget/EmailList.tsx',
        ['focus-visible:ring-2', 'focus-visible:ring-inset', 'focus-visible:ring-ring'],
      ],
      [
        'components/activity/report-viewer.tsx',
        ['focus-visible:outline-2', 'focus-visible:outline-ring', 'focus-visible:outline-offset-[-2px]'],
      ],
    ]
    for (const [rel, requiredClasses] of checks) {
      const source = fs.readFileSync(path.join(FRONTEND, rel), 'utf8')
      for (const cls of requiredClasses) {
        expect(source, `${rel} includes ${cls}`).toContain(cls)
      }
    }
  })
})
