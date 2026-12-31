/**
 * PRD-244 — every page wears one of the two frames.
 *
 * Gerard's review (2026-09-17): "SaaS has a lot more pages than local, so we
 * need to review the pages that were not done and convert — teams, workspace
 * admin etc." The shared primitives (`PageHeader`, `StatsBar`, `FilterTabs`)
 * render the Studio frame in the Studio style and the classic markup
 * otherwise, so a page built from them is a Studio page for free. A page that
 * hand-rolls its own `<h1>` block is not — it stays classic under Studio.
 *
 * This asserts every route reaches a frame: the shared `PageHeader`, or a
 * bespoke Studio editorial head (`cc-page` / `cc-h1`). A new page must do one
 * or the other, or be listed below with its reason.
 */
import { describe, it, expect } from 'vitest'
import { readFileSync, existsSync, readdirSync, statSync } from 'fs'
import path from 'path'

const APP = path.resolve(__dirname, '..')
const FRONTEND = path.resolve(__dirname, '..', '..')

/** Routes that legitimately carry no page header. */
const NO_HEADER: Record<string, string> = {
  '/': 'redirects to the workspace entry point',
  '/chat': 'a conversation surface, not a document page',
  '/rooms': 'a conversation surface like /chat (PRD-289): the list column carries the Rooms heading',
  '/rooms/[roomId]': 'permalink redirect to /rooms?room=<roomId> (PRD-312)',
  '/x/[...path]': "a theme's own route (registerRoute): the theme draws the page and its head, or the member is sent to /chat (or the 404)",
  '/missions': 'redirects to the Assignments Missions tab',
  '/playbooks': 'redirects to the Assignments Playbooks tab',
  '/pdlc/clusters': 'redirects to /pdlc/targets (PRD-327 unified Deploy Targets)',
  '/marketplace/widgets/[id]': 'item detail — the record’s own name is the title',
  '/agents/[agentId]/[[...tab]]': "the agent page (PRD-291): drawn by the agent segment's layout, whose head is the agent's own name; this page draws nothing",
  '/agents/new': 'the agent page (PRD-291): the agent list beside the New agent form, whose head is its own',
  '/settings': "the Settings page (PRD-293): the section list beside the open section, whose head is the section's own name",
  '/settings/[...section]': 'the Settings page (PRD-293): draws /settings, opened at one section',
  '/accept-invitation': 'auth flow',
  '/reset-password': 'auth flow',
  '/sso-callback': 'auth flow',
  '/tools/callback': 'OAuth return, redirects',
  '/tools/oauth/callback': 'OAuth 2.0 PKCE return (PRD-322), exchanges code and links back to Tools',
  '/tools/slack/callback': 'OAuth return (PRD-314), redirects to Settings, Channels',
  '/dev/reset-onboarding': 'developer utility',
  '/auth/signin/[[...rest]]': 'Clerk flow',
  '/auth/signup/[[...rest]]': 'Clerk flow',
  '/sign-in/[[...rest]]': 'Clerk flow',
  '/sign-in/cli': "auth flow: where a CLI sign-in waits for Continue (enterprise)",
  '/sign-in/phone': "auth flow: where a phone's sign-in waits for Continue (enterprise)",
  '/sign-up/[[...rest]]': 'Clerk flow',
}

// A page's frame can come from a component it imports from components/: the looks pages, for one,
// wear the core's note (components/theme-host/no-look-editor-note.tsx), which renders PageHeader.
const IMPORT = /import \{ ([A-Z][A-Za-z]+)[^}]*\} from ["']@\/components\/([^"']+)["']/g
const COMPONENTS = path.join(FRONTEND, 'components')
// A catch-all that draws its parent route's page (`import Page from '../page'`, PRD-292's
// /command-center/[...section]) wears that page's frame.
const PARENT_PAGE = /import [A-Z][A-Za-z]+ from ["']\.\.\/page["']/

function framed(file: string, depth = 0): boolean {
  const src = readFileSync(file, 'utf8')
  if (src.includes('<PageHeader') || src.includes('className="cc-page"') || src.includes('cc-h1')) return true
  if (depth > 1) return false
  if (PARENT_PAGE.test(src)) return framed(path.join(path.dirname(file), '..', 'page.tsx'), depth + 1)
  for (const [, , rel] of src.matchAll(IMPORT)) {
    if (rel.includes('main-layout')) continue
    for (const cand of [path.join(COMPONENTS, `${rel}.tsx`), path.join(COMPONENTS, rel, 'index.tsx')]) {
      if (existsSync(cand) && framed(cand, depth + 1)) return true
    }
  }
  return false
}

function routes(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry)
    if (statSync(full).isDirectory()) {
      if (entry !== '__tests__') routes(full, out)
    } else if (entry === 'page.tsx') {
      const rel = path.relative(APP, dir)
      out.push(rel === '' ? '/' : `/${rel}`)
    }
  }
  return out
}

describe('every page wears a frame', () => {
  const all = routes(APP).sort()

  it('finds the app’s routes', () => {
    expect(all.length).toBeGreaterThan(20)
    expect(all).toContain('/team')
    expect(all).toContain('/admin/workspaces')
  })

  it('lists in NO_HEADER only routes the app has', () => {
    expect(Object.keys(NO_HEADER).filter((route) => !all.includes(route))).toEqual([])
  })

  it('no route hand-rolls its page header', () => {
    const unframed = all.filter((r) => !(r in NO_HEADER) && !framed(path.join(APP, r === '/' ? '' : r, 'page.tsx')))
    expect(unframed, 'use PageHeader (or a cc-page editorial head), or record the route in NO_HEADER').toEqual([])
  })

  it("Agent Management's Org Chart and Skills are pages of their own, each on a frame (PRD-291 §4.10)", () => {
    for (const route of ['/agents/org-chart', '/agents/skills']) {
      expect(all, route).toContain(route)
      expect(route in NO_HEADER, route).toBe(false)
      expect(framed(path.join(APP, route, 'page.tsx')), route).toBe(true)
    }
  })

  it('the Knowledge Base sections have their route, and it wears the Documents page frame (PRD-291 §4.10)', () => {
    expect(all).toContain('/documents')
    expect(all).toContain('/documents/[...section]')
    expect(framed(path.join(APP, 'documents', '[...section]', 'page.tsx'))).toBe(true)
    expect(framed(path.join(APP, 'documents', 'page.tsx'))).toBe(true)
  })

  it('the Command Center sections have their route, and it wears the Command Center frame (PRD-292 §4.1)', () => {
    expect(all).toContain('/command-center')
    expect(all).toContain('/command-center/[...section]')
    expect('/command-center/[...section]' in NO_HEADER).toBe(false)
    expect(framed(path.join(APP, 'command-center', '[...section]', 'page.tsx'))).toBe(true)
  })

  it('the admin surfaces Gerard named are on the shared frame', () => {
    for (const rel of ['admin/workspaces/page.tsx', 'admin/plugins/page.tsx', 'admin/plugins/upload/page.tsx', 'team/page.tsx']) {
      const src = readFileSync(path.join(APP, rel), 'utf8')
      expect(src.match(/<h1 className="text-(2|3)xl font-bold/), rel).toBeNull()
    }
    for (const rel of ['admin/workspaces/page.tsx', 'admin/plugins/page.tsx']) {
      expect(readFileSync(path.join(APP, rel), 'utf8'), rel).toContain('<StatsBar')
    }
  })
})
