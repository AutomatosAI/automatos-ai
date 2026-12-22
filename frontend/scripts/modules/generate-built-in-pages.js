/**
 * PRD-288 §10.4 — writes lib/modules/built-in-pages.ts, the one file through which built-in
 * screens are compiled into the app, from the `frontend/ee/` folder.
 *
 * - With no `ee/` folder, or one that holds no pages file, it writes the registry exactly as it is
 *   committed (empty), so a checkout stays clean.
 * - With `ee/<folder>/pages.ts` files (each exporting MODULE_ID and PAGES, a record from page id to
 *   the screen's lazy import), it writes a registry that imports each and builds the map through
 *   lib/modules/built-in-page-map.ts, which checks every module id and page id against its grammar
 *   before it becomes a key.
 * - A pages file anywhere else, or in a folder whose name breaks the folder rule, is refused with a
 *   message naming it, and nothing is written.
 *
 * Only a folder name becomes code here, and only after it matches FOLDER_PATTERN. The ids stay data.
 *
 * package.json's predev and prebuild run it after the theme-sdk shims. Usage (from `frontend/`):
 *   node scripts/modules/generate-built-in-pages.js
 *
 * CommonJS on purpose, like scripts/theme-sdk/generate-shims.js: node runs it directly, and its
 * test requires it. renderRegistry is a pure function from the pages files found to the file's text.
 */
'use strict'

const fs = require('fs')
const path = require('path')

const FRONTEND_ROOT = path.resolve(__dirname, '..', '..')
const EE_DIR = 'ee'
const REGISTRY_FILE = 'lib/modules/built-in-pages.ts'
/** The one place a pages file may be: `<folder>/pages.ts`, directly under `ee/`. */
const PAGES_FILE = 'pages.ts'
/** The same file as the registry imports it. */
const PAGES_MODULE = 'pages'
/** Any file that looks like a pages file, wherever it is; each must be `<folder>/pages.ts`. */
const PAGES_FILE_NAME = /^pages\.[cm]?[jt]sx?$/
/** A folder under `ee/`: a lower-case letter, then up to 63 lower-case letters, digits, `_` or `-`. */
const FOLDER_PATTERN = /^[a-z][a-z0-9_-]{0,63}$/
const SKIP_DIRS = new Set(['node_modules'])

const HEADER = [
  '/**',
  ' * Written by frontend/scripts/modules/generate-built-in-pages.js before every `next dev` and',
  ' * `next build` (package.json predev and prebuild). Do not edit it by hand: the generator writes',
  ' * it again, and lib/__tests__/prd288-no-ee-in-core.test.ts holds it to what the generator writes.',
  ' *',
  ' * PRD-288 10.4: the built-in pages this build ships, a map from `<module id>/<page id>` to the',
  " * screen's lazy import. It is committed empty. A build with a `frontend/ee/` folder writes it from",
  " * that folder's `<folder>/pages.ts` files, each exporting MODULE_ID and PAGES. It is the one file",
  ' * of core that may import `frontend/ee/`, so an app with that folder deleted still builds.',
  ' */',
  "import { builtInPageKey, builtInPageMap, type BuiltInScreenLoader } from './built-in-page-map'",
]

/** The registry's body after the imports, with the list of imported pages files. */
function body(names) {
  return [
    '',
    '/** Every built-in page this build ships, by `<module id>/<page id>`. */',
    `export const BUILT_IN_PAGES: ReadonlyMap<string, BuiltInScreenLoader> = builtInPageMap([${names.join(', ')}])`,
    '',
    "/** The screen this build ships for a module's page, or null when it ships none. */",
    'export function builtInScreen(moduleId: string, pageId: string): BuiltInScreenLoader | null {',
    '  return BUILT_IN_PAGES.get(builtInPageKey(moduleId, pageId)) ?? null',
    '}',
    '',
  ]
}

/** The folder a found pages file names. Throws, naming the file, for one in the wrong place. */
function folderOf(file) {
  const parts = String(file).split('/')
  if (parts.length !== 2 || parts[1] !== PAGES_FILE) {
    throw new Error(`${EE_DIR}/${file}: a built-in pages file must be ${EE_DIR}/<folder>/${PAGES_FILE}, directly under ${EE_DIR}/.`)
  }
  if (!FOLDER_PATTERN.test(parts[0])) {
    throw new Error(`${EE_DIR}/${file}: the folder ${JSON.stringify(parts[0])} does not match ${FOLDER_PATTERN}.`)
  }
  return parts[0]
}

/**
 * The registry's text for the pages files found under `ee/` (paths relative to it, with `/`).
 * Pure: the same list in any order gives the same text. Throws before returning anything unchecked.
 */
function renderRegistry(pagesFiles) {
  const folders = pagesFiles.map(folderOf).sort()
  const names = folders.map((_folder, index) => `builtIn${index}`)
  const imports = folders.map((folder, index) => `import * as ${names[index]} from '@/${EE_DIR}/${folder}/${PAGES_MODULE}'`)
  return [...HEADER, ...imports, ...body(names)].join('\n')
}

/** Every file under `dir` that looks like a pages file, relative to `dir` with `/`; [] when `dir` does not exist. */
function findPagesFiles(dir, rel = '') {
  const here = path.join(dir, rel)
  if (!fs.existsSync(here)) return []
  return fs.readdirSync(here, { withFileTypes: true }).flatMap((entry) => {
    const child = rel === '' ? entry.name : `${rel}/${entry.name}`
    if (entry.isDirectory()) return SKIP_DIRS.has(entry.name) || entry.name.startsWith('.') ? [] : findPagesFiles(dir, child)
    return PAGES_FILE_NAME.test(entry.name) ? [child] : []
  })
}

/** The registry's text for the frontend at `frontendRoot`. */
function generateRegistry(frontendRoot = FRONTEND_ROOT) {
  return renderRegistry(findPagesFiles(path.join(frontendRoot, EE_DIR)))
}

function main() {
  try {
    const text = generateRegistry(FRONTEND_ROOT)
    const target = path.join(FRONTEND_ROOT, REGISTRY_FILE)
    const current = fs.existsSync(target) ? fs.readFileSync(target, 'utf8') : null
    if (current === text) {
      console.log(`${REGISTRY_FILE} is up to date`)
      return
    }
    fs.writeFileSync(target, text)
    console.log(`wrote ${REGISTRY_FILE}`)
  } catch (error) {
    console.error(`generate-built-in-pages: ${error instanceof Error ? error.message : String(error)}`)
    process.exit(1)
  }
}

module.exports = { EE_DIR, REGISTRY_FILE, FOLDER_PATTERN, renderRegistry, findPagesFiles, generateRegistry, main }

if (require.main === module) main()
