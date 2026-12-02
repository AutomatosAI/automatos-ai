import { expect, test, type Page, type Response } from '@playwright/test'
import { computedStyleOf } from '../support/computed-style'
import { chooseCoreStyle, STUDIO_STYLE } from '../support/hello-theme'
import { keptMenu, menuAnswered, sectionEntryCount, servedMenu } from '../support/modules'
import { watchPage, type PageWatch } from '../support/watch'

// PRD-288 Wave 2: a full page load with the menu kept on this device still draws Studio styled.
//
// On 2 Dec 2026 PRD-288 Wave 1 (#1727) kept the last served menu in localStorage
// (frontend/lib/menu/keep.ts, `automatos.menu.<workspaceId>`) and drew it straight after load. On the
// second full load, with a menu kept, Studio drew with no styles: every Studio rule hangs off the
// `studio` class the theme boot script puts on <html> as the page is parsed, and when React rebuilt the
// page in the browser the class was gone. #1729 fixed it (lib/menu/store.ts useMenuState,
// lib/theme-host/boot-classes.ts). Every other spec starts with empty browser storage, so none did a
// second full load with something kept.
//
// After each full load the spec waits for the page to settle before it reads a style: the served menu
// answered (MenuLoader asks for it only once the workspace is known, after the kept menu was drawn,
// so the update that broke the page has happened by then) and the sidebar draws the served entries
// (the server's HTML draws none, so they come from the browser's menu store). Only then does it read
// the class on <html> and the first entry's computed `display`, which is `flex` under Studio's rule
// (`.studio .sh-side .sh-item`, app/globals.css) and `inline` when no Studio rule applies.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const FIRST_PATH = '/agents'
/** Another core page inside MainLayout, opened with a full load (page.goto), not a client navigation. */
const OTHER_PATH = '/deliverables'
const RELOADS = 2
const STUDIO_CLASS = /\bstudio\b/
/** The served sections' entries in Studio's sidebar (components/layout/studio-sidebar.tsx); the footer is outside the nav. */
const SIDEBAR_ENTRIES = '.sh-side nav[aria-label="Main"] a.sh-item'
const STUDIO_ENTRY_DISPLAY = 'flex'

/** Waits until this browser keeps a menu for its last used workspace. */
async function expectMenuKept(page: Page): Promise<void> {
  await expect.poll(() => keptMenu(page), { message: 'the browser keeps the served menu for its workspace' }).not.toBeNull()
}

/** After a full load: once the page settled (above), Studio's shell is styled and the sidebar holds the served entries. */
async function expectStyledShell(page: Page, answered: Promise<Response>, watch: PageWatch, when: string): Promise<void> {
  const served = sectionEntryCount(await servedMenu(await answered))
  expect(served, `${when}: the served menu has entries`).toBeGreaterThan(0)
  await expect(page.locator(STUDIO_STYLE.shell), `${when}: the Studio shell draws`).toBeVisible()
  const entries = page.locator(SIDEBAR_ENTRIES)
  await expect(entries, `${when}: the sidebar draws the served entries`).toHaveCount(served)

  await expect(page.locator('html'), `${when}: <html> keeps the studio class`).toHaveClass(STUDIO_CLASS)
  expect(await computedStyleOf(entries.first(), 'display'), `${when}: Studio's rule lays out the first sidebar entry`).toBe(
    STUDIO_ENTRY_DISPLAY,
  )
  expect(watch.pageErrors, `${when}: no page error`).toEqual([])
}

// Guards the second and every later full load with a menu kept in localStorage: each must still draw
// Studio styled. It must fail if <html> loses `studio` after a reload (or after a full load of another
// page), because then the first sidebar entry is no longer laid out by Studio's rule.
test('a full load with the menu kept on this device still draws Studio styled', { tag: '@smoke' }, async ({ page }) => {
  const watch = watchPage(page)
  await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)

  const first = menuAnswered(page)
  await page.goto(FIRST_PATH)
  await expectStyledShell(page, first, watch, 'the first load')

  for (let round = 1; round <= RELOADS; round += 1) {
    await expectMenuKept(page)
    const answered = menuAnswered(page)
    await page.reload()
    await expectStyledShell(page, answered, watch, `reload ${round}`)
  }

  await expectMenuKept(page)
  const other = menuAnswered(page)
  await page.goto(OTHER_PATH)
  await expectStyledShell(page, other, watch, `a full load of ${OTHER_PATH}`)
})
