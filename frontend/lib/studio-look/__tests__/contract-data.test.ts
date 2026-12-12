// @vitest-environment node
/**
 * PRD-301 §4.2, §4.5, §4.6 (US-103, US-201, US-203) — core's contract data, read as the server serves it.
 *
 * - Presets (`orchestrator/services/themes/data/studio_presets.json`): the six named in §4.2. *Studio*'s
 *   colours are null (nothing is painted); every preset with colours derives, through the browser's own
 *   derivation, tokens that pass the editor's check in both tones at the preset's own border width
 *   ("a preset always passes").
 * - Fonts (`studio_fonts.json`): every font of the list is one the web can paint, with the same role, and
 *   offers only heading weights the web ships for it; every bundled one has its files and its variable in
 *   app/studio-fonts.ts.
 */
import { existsSync, readdirSync, readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { checkStudioColours } from '../check'
import type { StudioFont, StudioPreset } from '../contract'
import { STUDIO_WEB_FONTS, studioFontFileVariable } from '../fonts'
import { MAX_SAVED_LOOKS } from '../saved-looks'
import { deriveStudioTokens } from '../tokens'

const REPO_ROOT = path.resolve(__dirname, '../../../..')
const FRONTEND = path.join(REPO_ROOT, 'frontend')
const DATA_DIR = path.join(REPO_ROOT, 'orchestrator/services/themes/data')
const PRESET_IDS = ['studio', 'plain', 'soft', 'sharp', 'report', 'compact']
/** Core's own faces (app/core-fonts.ts), not under app/fonts/studio. */
const CORE_FONT_IDS = ['geist', 'geist-mono', 'newsreader']

/** A data file's list: the file is the list itself, or an object holding it under `key`. */
function listIn<T>(file: string, key: string): T[] {
  const data: unknown = JSON.parse(readFileSync(path.join(DATA_DIR, file), 'utf8'))
  if (Array.isArray(data)) return data as T[]
  const held = (data as Record<string, unknown>)[key]
  expect(Array.isArray(held), `${file} holds a list, or a list under "${key}"`).toBe(true)
  return held as T[]
}

const presets = () => listIn<StudioPreset>('studio_presets.json', 'presets')
const fonts = () => listIn<StudioFont>('studio_fonts.json', 'fonts')

describe('studio_presets.json', () => {
  it('holds the six presets of §4.2', () => {
    expect(presets().map((preset) => preset.id).sort()).toEqual([...PRESET_IDS].sort())
  })

  it("keeps Studio's colours null: Studio's own, nothing painted", () => {
    expect(presets().find((preset) => preset.id === 'studio')?.look.colours).toBeNull()
  })

  it('derives, for every preset with colours, tokens that pass the check in both tones', () => {
    const failing = presets().flatMap((preset) => {
      const colours = preset.look.colours
      if (colours === null) return []
      const tokens = deriveStudioTokens(colours.light, colours.dark)
      return checkStudioColours({ ...colours, tokens }).map((error) => `${preset.id}: ${error.message}`)
    })
    expect(failing).toEqual([])
  })
})

describe('studio_look_limits.json', () => {
  it("caps saved looks where the editor does", () => {
    const limits = JSON.parse(readFileSync(path.join(DATA_DIR, 'studio_look_limits.json'), 'utf8')) as Record<string, unknown>
    expect(limits.maxSavedLooks).toBe(MAX_SAVED_LOOKS)
  })
})

describe('studio_fonts.json', () => {
  it('lists only fonts the web paints, each in the same role', () => {
    const web = new Map(STUDIO_WEB_FONTS.map((font) => [font.id, font]))
    fonts().forEach((font) => expect({ id: font.id, role: web.get(font.id)?.role }).toEqual({ id: font.id, role: font.role }))
  })

  it('offers only heading weights the web ships for each font', () => {
    const web = new Map(STUDIO_WEB_FONTS.map((font) => [font.id, font]))
    fonts().forEach((font) => {
      const shipped: readonly number[] = web.get(font.id)?.weights ?? []
      expect({ id: font.id, extra: font.weights.filter((weight) => !shipped.includes(weight)) }).toEqual({ id: font.id, extra: [] })
    })
  })
})

describe('the bundled font files', () => {
  const loader = readFileSync(path.join(FRONTEND, 'app/studio-fonts.ts'), 'utf8')
  const bundled = STUDIO_WEB_FONTS.filter((font) => !CORE_FONT_IDS.includes(font.id))

  it.each(bundled.map((font) => font.id))('%s has its directory, a licence and its variable', (id) => {
    const dir = path.join(FRONTEND, 'app/fonts/studio', id)
    expect(existsSync(dir)).toBe(true)
    const files = readdirSync(dir)
    expect(files.some((name) => /^(OFL|LICENSE).*\.txt$/.test(name))).toBe(true)
    expect(files.some((name) => name.endsWith('.ttf'))).toBe(true)
    expect(loader).toContain(`variable: '${studioFontFileVariable(id)}'`)
    expect(loader).toContain(`./fonts/studio/${id}/`)
  })

  it('loads none of them up front', () => {
    const calls = loader.match(/localFont\(/g) ?? []
    const lazy = loader.match(/^\s+preload: false,$/gm) ?? []
    expect(calls.length).toBe(bundled.length)
    expect(lazy.length).toBe(calls.length)
  })
})
