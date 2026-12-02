// @vitest-environment node
/**
 * PRD-288 §10.6 (D31), guard one, the browser's half — core runs without built-in code.
 *
 * Built-in screens live in `frontend/ee/` when a build has it, and reach the app through one file:
 * the registry lib/modules/built-in-pages.ts, which scripts/modules/generate-built-in-pages.js
 * writes before every dev server and build (§10.4). So:
 *
 * - No file of the frontend outside `ee/` names anything under `ee/`, by `@/ee/…` or by a relative
 *   path, in an import, export-from, import(), require(), vi.mock() id, import type or stylesheet
 *   reference (read through the TypeScript compiler and the stylesheet's syntax,
 *   ./module-references.ts, so a comment or a string never counts). The registry alone may.
 * - While `frontend/ee/` does not exist, the registry is exactly the empty one the generator writes,
 *   as committed. On a checkout with the folder, it is what the generator writes for that folder.
 * - Tailwind reads `ee/`, so a built-in screen's classes are not dropped from the stylesheet.
 *
 * The scan cannot pass on nothing: it must read the registry and more than MIN_SCANNED_FILES files,
 * and see the real references MUST_SEE names.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'fs'
import { createRequire } from 'module'
import path from 'path'
import { describe, expect, it } from 'vitest'

import config from '../../tailwind.config'
import { cssReferences, moduleSpecifiers } from './module-references'

interface Generator {
  renderRegistry: (pagesFiles: readonly string[]) => string
  generateRegistry: (frontendRoot: string) => string
}

const FRONTEND = path.resolve(__dirname, '../..')
const load = createRequire(import.meta.url)
const generator = load('../../scripts/modules/generate-built-in-pages.js') as Generator
/** Parsing every source file of the frontend takes a few seconds; the default 5 s is too tight on a busy runner. */
const SCAN_TIMEOUT_MS = 120_000

const EE = 'ee'
const REGISTRY = 'lib/modules/built-in-pages.ts'
const EE_GLOB = './ee/**/*.{js,ts,jsx,tsx,mdx}'
/** The frontend holds over 2,000 source files; a scan that reads fewer than this read the wrong tree. */
const MIN_SCANNED_FILES = 1500
const SKIP_DIRS: ReadonlySet<string> = new Set(['node_modules', '.next', 'out', 'coverage', '.turbo', '.vercel'])
const SCRIPT = /\.(tsx?|jsx?|mjs|cjs)$/
const STYLESHEET = /\.css$/

/** Real references the scan must see: the registry's own import, its reader, and the route's. */
const MUST_SEE: readonly string[] = [
  `${REGISTRY}: ./built-in-page-map`,
  'components/modules/built-in-page.tsx: @/lib/modules/built-in-pages',
  'app/m/[namespace]/[slug]/[[...rest]]/page.tsx: @/components/modules/module-page-host',
]

/** Every script and stylesheet of the frontend outside `ee/`, relative to it. */
function sourcesUnder(rel: string): string[] {
  return readdirSync(path.join(FRONTEND, rel)).flatMap((entry) => {
    const child = rel === '' ? entry : `${rel}/${entry}`
    if (statSync(path.join(FRONTEND, child)).isDirectory()) {
      const skipped = SKIP_DIRS.has(entry) || entry.startsWith('.') || child === EE
      return skipped ? [] : sourcesUnder(child)
    }
    return SCRIPT.test(entry) || STYLESHEET.test(entry) ? [child] : []
  })
}

/** The frontend path a reference written in `file` names; null for a package or a URL. */
function targetOf(file: string, reference: string): string | null {
  if (reference.startsWith('@/')) return path.posix.normalize(reference.slice(2))
  if (reference.startsWith('.')) return path.posix.normalize(path.posix.join(path.posix.dirname(file), reference))
  return null
}

function isUnderEe(target: string): boolean {
  return target === EE || target.startsWith(`${EE}/`)
}

/** True for a reference into `ee/` from any file but the registry. */
function refusedReference(file: string, reference: string): boolean {
  const target = targetOf(file, reference)
  return file !== REGISTRY && target !== null && isUnderEe(target)
}

function referencesOf(file: string, text: string): string[] {
  return STYLESHEET.test(file) ? cssReferences(text) : moduleSpecifiers(file, text)
}

const FILES = sourcesUnder('')
const parsed: { references: readonly string[] | null } = { references: null }

/** `file: reference` for every reference in the frontend outside `ee/`; parsed once, in the first test that asks. */
function allReferences(): readonly string[] {
  if (parsed.references === null) {
    parsed.references = FILES.flatMap((file) =>
      referencesOf(file, readFileSync(path.join(FRONTEND, file), 'utf8')).map((reference) => `${file}: ${reference}`),
    )
  }
  return parsed.references
}

describe('PRD-288 §10.6 — the scan reads the whole frontend outside ee/', () => {
  it('reads the registry and a sensible number of files, and sees the references it must', () => {
    expect(FILES).toContain(REGISTRY)
    expect(FILES.length).toBeGreaterThan(MIN_SCANNED_FILES)
    expect(FILES.filter((file) => file === EE || file.startsWith(`${EE}/`))).toEqual([])
    expect(MUST_SEE.filter((entry) => !allReferences().includes(entry))).toEqual([])
  }, SCAN_TIMEOUT_MS)

  it('tells a reference into ee/ from one that only looks like it', () => {
    const refused: ReadonlyArray<readonly [string, string]> = [
      ['app/m/page.tsx', '@/ee/example/pages'], ['components/x.tsx', '../ee/example/overview'],
      ['lib/modules/x.ts', '../../ee/example/pages'], ['next.config.js', './ee/example/pages'],
      ['x.ts', '@/ee'], ['lib/x.ts', '@/lib/../ee/a'], ['app/globals.css', '../ee/example/screen.css'],
    ]
    const kept: ReadonlyArray<readonly [string, string]> = [
      [REGISTRY, '@/ee/example/pages'], ['x.ts', '@/eel/a'], ['x.ts', '@/components/ee/a'],
      ['lib/ee/x.ts', './y'], ['x.ts', 'ee/a'], ['x.ts', 'react'],
    ]
    expect(refused.filter(([file, reference]) => !refusedReference(file, reference))).toEqual([])
    expect(kept.filter(([file, reference]) => refusedReference(file, reference))).toEqual([])
  })
})

describe('PRD-288 §10.6 — core references no built-in code', () => {
  it('has no reference into ee/ from any file but the registry', () => {
    const refused = allReferences().filter((entry) => {
      const at = entry.indexOf(': ')
      return refusedReference(entry.slice(0, at), entry.slice(at + 2))
    })
    expect(refused).toEqual([])
  }, SCAN_TIMEOUT_MS)

  it('holds the registry to the empty one while frontend/ee does not exist', () => {
    const registry = readFileSync(path.join(FRONTEND, REGISTRY), 'utf8')
    const hasEe = existsSync(path.join(FRONTEND, EE))
    expect(registry).toBe(hasEe ? generator.generateRegistry(FRONTEND) : generator.renderRegistry([]))
    if (!hasEe) expect(registry).toContain('builtInPageMap([])')
  })

  it("has Tailwind read ee/, so a built-in screen's classes are kept", () => {
    expect(config.content).toContain(EE_GLOB)
  })
})
