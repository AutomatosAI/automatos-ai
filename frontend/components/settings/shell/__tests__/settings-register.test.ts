/**
 * PRD-293 §4.8, US-306, US-413 — the browser's copy of the settings register (../settings-register.ts) against
 * the committed dump, `orchestrator/reports/settings-register.json`, read from the repository as the route
 * manifest is read in the api-client tests:
 *
 * - the copy holds every setting of the dump, field for field and in its order, and nothing else;
 * - a section's field names a key the dump holds, in that section (the PRD's frontend test).
 *
 * "A section's field", kept simple: in a file under components/settings/sections/<section>/ that names a
 * system-settings category (a `…CATEGORY = '<category>'` constant), every key written there as a literal: a
 * `…_KEY = '<key>'` constant, the literals of a `…_KEYS = [...]` list, and a `key: '<key>'` property. Each must be a
 * key the dump holds under one of that file's categories, with the folder's section. A key built at runtime, a
 * workspace setting's path, or a key in a file that names no category is not seen.
 */
import { readFileSync, readdirSync, statSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { isSettingsSectionId } from '@/lib/settings/sections'

import { SETTINGS_REGISTER, WORKSPACE_CATEGORY, advancedSettingsOf } from '../settings-register'

const REPO = path.resolve(__dirname, '..', '..', '..', '..', '..')
const DUMP = path.join(REPO, 'orchestrator', 'reports', 'settings-register.json')
const SECTIONS_DIR = path.join(REPO, 'frontend', 'components', 'settings', 'sections')

interface DumpEntry {
  readonly category: string
  readonly key: string
  readonly section: string
  readonly label: string
  readonly advanced: boolean
}

const dump = (JSON.parse(readFileSync(DUMP, 'utf8')) as { settings: DumpEntry[] }).settings

const CATEGORY_CONST = /const\s+[A-Z_]*CATEGORY\s*=\s*'([a-z_]+)'/g
const KEY_CONST = /const\s+[A-Z_]*_KEY\s*(?::[^=]+)?=\s*'([a-z][a-z0-9_.]*)'/g
const KEY_LIST = /const\s+[A-Z_]*_KEYS\s*(?::[^=]+)?=\s*\[([^\]]*)\]/g
const KEY_PROP = /\bkey:\s*'([a-z][a-z0-9_.]*)'/g
const LITERAL = /'([a-z][a-z0-9_.]*)'/g
const SOURCE = /\.tsx?$/
const TESTS_DIR = '__tests__'

/** Every source file under `dir`, tests left out. */
function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name)
    if (statSync(full).isDirectory()) return name === TESTS_DIR ? [] : sourceFiles(full)
    return SOURCE.test(name) ? [full] : []
  })
}

const captures = (text: string, pattern: RegExp) => [...text.matchAll(pattern)].map((match) => match[1])

/** The keys a file writes as literals (the definition above). */
function keysIn(text: string): string[] {
  const listed = captures(text, KEY_LIST).flatMap((list) => captures(list, LITERAL))
  return [...captures(text, KEY_CONST), ...listed, ...captures(text, KEY_PROP)]
}

interface SectionFile {
  readonly file: string
  readonly section: string
  readonly categories: readonly string[]
  readonly keys: readonly string[]
}

const sectionFiles: SectionFile[] = sourceFiles(SECTIONS_DIR).flatMap((file) => {
  const text = readFileSync(file, 'utf8')
  const categories = captures(text, CATEGORY_CONST)
  if (categories.length === 0) return []
  const section = path.relative(SECTIONS_DIR, file).split(path.sep)[0]
  return [{ file: path.relative(SECTIONS_DIR, file), section, categories, keys: keysIn(text) }]
})

describe('the register in the browser', () => {
  it('holds every setting of the committed dump, field for field and in its order', () => {
    const fromDump = dump.map(({ category, key, section, label, advanced }) => ({ category, key, section, label, advanced }))
    expect(SETTINGS_REGISTER).toEqual(fromDump)
  })

  it('names only sections Settings has', () => {
    expect(SETTINGS_REGISTER.filter((entry) => !isSettingsSectionId(entry.section))).toEqual([])
  })

  it("a section's Advanced rows are the dump's advanced system settings of that section", () => {
    const fromDump = dump.filter((entry) => entry.section === 'limits' && entry.advanced && entry.category !== WORKSPACE_CATEGORY)
    expect(advancedSettingsOf('limits').map((entry) => `${entry.category}.${entry.key}`))
      .toEqual(fromDump.map((entry) => `${entry.category}.${entry.key}`))
    expect(advancedSettingsOf('about')).toEqual([])
  })
})

describe("a section's field names a key the dump holds (§4.8)", () => {
  it('reads the section files that name a system-settings category', () => {
    expect([...new Set(sectionFiles.map((found) => found.section))])
      .toEqual(expect.arrayContaining(['limits', 'logging', 'models', 'voice', 'socials', 'blocked-actions']))
    expect(sectionFiles.flatMap((found) => found.keys).length).toBeGreaterThanOrEqual(12)
  })

  it('finds every such key in the dump, in its section, under one of the file’s categories', () => {
    const unknown = sectionFiles.flatMap(({ file, section, categories, keys }) => keys
      .filter((key) => !dump.some((entry) => entry.key === key && entry.section === section && categories.includes(entry.category)))
      .map((key) => `${file}: ${key}`))
    expect(unknown).toEqual([])
  })
})
