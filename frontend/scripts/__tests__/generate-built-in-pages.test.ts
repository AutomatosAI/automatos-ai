// @vitest-environment node
/**
 * PRD-288 §10.4 — scripts/modules/generate-built-in-pages.js writes lib/modules/built-in-pages.ts
 * from the `frontend/ee/` folder before every dev server and build.
 *
 * - With no `ee/` folder, or one with no pages file, it writes the committed registry byte for
 *   byte, so a checkout stays clean (the test reads the committed file).
 * - With `ee/<folder>/pages.ts` files it imports each, in a stable order, and builds the map.
 * - A pages file anywhere else, or in a folder whose name breaks the rule, is refused, named.
 */
import fs from 'fs'
import os from 'os'
import path from 'path'
import { createRequire } from 'module'
import ts from 'typescript'
import { afterEach, describe, expect, it } from 'vitest'

interface Generator {
  EE_DIR: string
  REGISTRY_FILE: string
  renderRegistry: (pagesFiles: readonly string[]) => string
  findPagesFiles: (dir: string) => string[]
  generateRegistry: (frontendRoot: string) => string
}

const load = createRequire(import.meta.url)
const SCRIPT = load.resolve('../modules/generate-built-in-pages.js')
const generator = load(SCRIPT) as Generator
const FRONTEND = path.resolve(path.dirname(SCRIPT), '..', '..')
const COMMITTED = fs.readFileSync(path.join(FRONTEND, generator.REGISTRY_FILE), 'utf8')
const EMPTY_LIST = 'builtInPageMap([])'
const HELPER_IMPORT = "import { builtInPageKey, builtInPageMap, type BuiltInScreenLoader } from './built-in-page-map'"
const PAGES_SOURCE = "export const MODULE_ID = 'automatos.example'\nexport const PAGES = { overview: () => import('./overview') }\n"

const dirs: string[] = []

/** A temporary frontend root holding `files` (paths relative to it). */
function tempRoot(files: readonly string[]): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'built-in-pages-'))
  dirs.push(dir)
  for (const rel of files) {
    fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true })
    fs.writeFileSync(path.join(dir, rel), PAGES_SOURCE)
  }
  return dir
}

/** The committed registry with `folders` imported, in that order. */
function registryImporting(folders: readonly string[]): string {
  const names = folders.map((_folder, index) => `builtIn${index}`)
  const imports = folders.map((folder, index) => `\nimport * as ${names[index]} from '@/ee/${folder}/pages'`).join('')
  return COMMITTED.replace(HELPER_IMPORT, `${HELPER_IMPORT}${imports}`).replace(EMPTY_LIST, `builtInPageMap([${names.join(', ')}])`)
}

function syntaxErrors(text: string): number {
  const out = ts.transpileModule(text, { fileName: 'built-in-pages.ts', reportDiagnostics: true })
  return out.diagnostics?.length ?? 0
}

afterEach(() => {
  for (const dir of dirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true })
})

describe('PRD-288 §10.4 — with no built-in code', () => {
  it('writes the committed registry byte for byte', () => {
    expect(COMMITTED).toContain('Do not edit it by hand')
    expect(COMMITTED).toContain(EMPTY_LIST)
    expect(generator.renderRegistry([])).toBe(COMMITTED)
  })

  it('writes it for a frontend with no ee folder, and for one with no pages file in it', () => {
    expect(generator.generateRegistry(tempRoot([]))).toBe(COMMITTED)
    expect(generator.generateRegistry(tempRoot(['ee/example/overview.tsx', 'ee/example/README.ts']))).toBe(COMMITTED)
  })
})

describe('PRD-288 §10.4 — with built-in code', () => {
  it('imports one module and builds the map from it', () => {
    const text = generator.generateRegistry(tempRoot(['ee/example/pages.ts', 'ee/example/overview.tsx']))
    expect(text).toBe(registryImporting(['example']))
    expect(text).toContain("import * as builtIn0 from '@/ee/example/pages'")
    expect(text).toContain('builtInPageMap([builtIn0])')
    expect(syntaxErrors(text)).toBe(0)
  })

  it('imports two modules in a stable order, whatever order they are found in', () => {
    const expected = registryImporting(['alpha', 'beta'])
    expect(generator.generateRegistry(tempRoot(['ee/beta/pages.ts', 'ee/alpha/pages.ts']))).toBe(expected)
    expect(generator.renderRegistry(['beta/pages.ts', 'alpha/pages.ts'])).toBe(expected)
    expect(generator.renderRegistry(['alpha/pages.ts', 'beta/pages.ts'])).toBe(expected)
    expect(syntaxErrors(expected)).toBe(0)
  })

  it('finds every file that looks like a pages file, at any depth, and skips node_modules', () => {
    const root = tempRoot(['ee/a/pages.ts', 'ee/a/screens/pages.tsx', 'ee/a/node_modules/x/pages.ts', 'ee/b/overview.tsx'])
    expect(generator.findPagesFiles(path.join(root, 'ee')).sort()).toEqual(['a/pages.ts', 'a/screens/pages.tsx'])
    expect(generator.findPagesFiles(path.join(root, 'no-such-folder'))).toEqual([])
  })
})

describe('PRD-288 §10.4 — a pages file in the wrong place', () => {
  it.each([
    ['directly under ee/', ['ee/pages.ts'], 'ee/pages.ts: a built-in pages file must be ee/<folder>/pages.ts'],
    ['one folder too deep', ['ee/example/screens/pages.ts'], 'ee/example/screens/pages.ts: a built-in pages file must be'],
    ['under another name', ['ee/example/pages.tsx'], 'ee/example/pages.tsx: a built-in pages file must be'],
    ['in a folder whose name breaks the rule', ['ee/Example/pages.ts'], 'ee/Example/pages.ts: the folder "Example" does not match'],
    ['in a folder whose name could break out of the import', ["ee/x'y/pages.ts"], "the folder \"x'y\" does not match"],
  ])('is refused, named, %s', (_label, files, message) => {
    expect(() => generator.generateRegistry(tempRoot(files))).toThrow(message)
  })

  it('refuses the whole registry when one file of several is in the wrong place', () => {
    expect(() => generator.renderRegistry(['alpha/pages.ts', 'alpha/more/pages.ts'])).toThrow('ee/alpha/more/pages.ts')
  })
})
