// @vitest-environment node
/**
 * Tailwind writes a rule only for the class names it finds in the files of `content`. Tickets and Mission
 * tasks keep theirs in types/, beside the data, so a name used nowhere else has no rule unless types/ is
 * read. This compiles the real config over the types/ and lib/ files it lists and looks for each name.
 */
import path from 'path'
import postcss from 'postcss'
import tailwindcss from 'tailwindcss'
import { beforeAll, describe, expect, it } from 'vitest'

import config from '../../tailwind.config'
import { STATUS_CONFIG } from '@/types/board'
import { TASK_STATE_CONFIG } from '@/types/missions'
import { FRONTEND } from './class-lists'

const DATA_FOLDERS = ['./types/', './lib/']
/** Compiling reads every file of both folders; the default 10 s is tight on a busy runner. */
const COMPILE_TIMEOUT_MS = 60_000

const CLASS_NAMES = [
  ...Object.values(STATUS_CONFIG).map(({ dotColor }) => dotColor),
  ...Object.values(TASK_STATE_CONFIG).flatMap(({ color, borderClass, bgClass }) => [color, borderClass, bgClass]),
]

let selectors: ReadonlySet<string> = new Set()

beforeAll(async () => {
  const globs = (config.content as string[]).filter((glob) => DATA_FOLDERS.some((folder) => glob.startsWith(folder)))
  const content = globs.map((glob) => path.join(FRONTEND, glob))
  const compiled = await postcss([tailwindcss({ ...config, content })]).process('@tailwind utilities;', { from: undefined })
  const found = new Set<string>()
  compiled.root.walkRules((rule) => {
    found.add(rule.selector.replace(/\\/g, ''))
  })
  selectors = found
}, COMPILE_TIMEOUT_MS)

describe('class names kept beside their data', () => {
  it.each([...new Set(CLASS_NAMES)])('%s has a rule', (name) => {
    expect(selectors).toContain(`.${name}`)
  })
})
