import fs from 'fs'
import path from 'path'
import type { Page } from '@playwright/test'
import { fulfillBackendJson } from './backend-route'
import { chooseCoreStyle, STUDIO_STYLE } from './hello-theme'

// PRD-321: the pages under /pdlc, and how a spec opens one. Their reads are answered with sample data, or refused;
// the session, the menu and the settings come from the real backend.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const PDLC_ROOT = '/api/v1/pdlc'
/** Whether the module is on: it decides what the pages are, so it is answered even when everything else is refused. */
const STATUS_PATH = `${PDLC_ROOT}/changes/status`
/** What a person can connect: read through the workspace, whose id only the real backend knows. */
const GITHUB_REPOS = /^\/api\/workspaces\/[^/]+\/(github\/repos)$/
const OK = 200
const REFUSED = 500
const READS: ReadonlySet<string> = new Set(['GET', 'OPTIONS'])
const RESPONSES_FILE = path.resolve(__dirname, '..', 'fixtures', 'pdlc', 'responses.json')
const RESPONSES = JSON.parse(fs.readFileSync(RESPONSES_FILE, 'utf8')) as Readonly<Record<string, unknown>>

export interface PdlcPage {
  readonly path: string
  /** The title of the page with the sample data in it. */
  readonly title: string
}

export const PDLC_PAGES: readonly PdlcPage[] = [
  { path: '/pdlc', title: 'Apps' },
  { path: '/pdlc/apps/app-1', title: 'Customer Portal' },
  { path: '/pdlc/changes/run-42', title: 'Add card payments' },
  { path: '/pdlc/check', title: 'Check a change' },
  { path: '/pdlc/build', title: 'Build something new' },
  { path: '/pdlc/connect', title: 'Connect an app' },
  { path: '/pdlc/reviews', title: 'Reviews' },
  { path: '/pdlc/compound', title: 'Lessons' },
  { path: '/pdlc/targets', title: 'Hosting' },
  { path: '/pdlc/settings', title: 'Who approves' },
]

/** The sample answer's key for an address, or null for one that is not these pages' own. */
function keyOf(url: URL): string | null {
  const asked = url.pathname.replace(/\/$/, '')
  return asked.startsWith(`${PDLC_ROOT}/`) ? asked : GITHUB_REPOS.exec(asked)?.[1] ?? null
}

/** Answers every read of these pages. One that has no sample answer is refused, and named in the list this returns. */
async function answerReads(page: Page, refuse: boolean): Promise<readonly string[]> {
  const unplanned: string[] = []
  await page.route((url) => keyOf(url) !== null, async (route) => {
    const request = route.request()
    if (!READS.has(request.method())) return route.abort()
    const asked = keyOf(new URL(request.url())) ?? ''
    const known = asked in RESPONSES
    if (!known) unplanned.push(asked)
    if (!known || (refuse && asked !== STATUS_PATH)) return fulfillBackendJson(route, REFUSED, { detail: 'Internal Server Error' })
    return fulfillBackendJson(route, OK, RESPONSES[asked])
  })
  return unplanned
}

interface Opening {
  /** The backend refuses every read but the one that says the module is on. */
  readonly refuse?: boolean
}

/** Opens `address` in Studio. Returns the reads that the sample data has no answer for, which grows as the page asks. */
export async function openPdlcPage(page: Page, address: string, { refuse = false }: Opening = {}): Promise<readonly string[]> {
  await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)
  const unplanned = await answerReads(page, refuse)
  await page.goto(address)
  return unplanned
}
