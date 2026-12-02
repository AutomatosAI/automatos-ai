import { expect, test, type APIRequestContext, type Page } from '@playwright/test'
import { chooseCoreStyle, STUDIO_STYLE } from '../support/hello-theme'
import {
  addModulePackage,
  expectAddedOff,
  keptMenuText,
  menuAnswered,
  newLaneModule,
  removeModulePackage,
  servedMenu,
  switchModuleOff,
  switchModuleOn,
  type LaneModule,
} from '../support/modules'
import { watchPage, type PageWatch } from '../support/watch'

// PRD-288 Wave 2 (@modules): a module a workspace switched on has its section in the menu and its own
// page. A throwaway data-only package (support/modules.ts) is added to the lane's one backend and
// switched on in its workspace through the routes the Modules screen calls; under the Studio style the
// sidebar shows the module's section (its name in upper case) and its one entry, which leads to
// /m/<namespace>/<slug>, where the host's plain page (components/modules/module-plain-page.tsx) shows
// the module's name and state inside the Studio shell, on arrival and again after a reload (a full load
// with the menu kept). Pass or fail, the module is then switched off and its package removed, and the
// section is gone after a reload.
//
// It changes the backend every other spec reads (the menu), so it carries its own tag and runs in its
// own workflow step, after the main one, one test at a time on one browser project.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const CORE_PATH = '/agents'
const STUDIO_CLASS = /\bstudio\b/
const SIDEBAR = '.sh-side'
const SECTION_HEADINGS = `${SIDEBAR} .sh-group`
const SIDEBAR_ENTRIES = `${SIDEBAR} nav[aria-label="Main"] a.sh-item`
/** The plain page's parts (module-plain-page.tsx, components/shared/page-header.tsx). */
const PAGE_TITLE = 'page-title'
const MODULE_FACTS = 'module-facts'
const MODULE_STATE = 'module-state'
const CANNOT_USE = 'module-cannot-use'
/** The badge of the `on` state (lib/modules/labels.ts STATE_LABELS). */
const STATE_ON_LABEL = 'On'

function sectionHeading(page: Page, lane: LaneModule) {
  return page.locator(SECTION_HEADINGS).filter({ hasText: new RegExp(`^${lane.sectionLabel}$`) })
}

function moduleEntry(page: Page, lane: LaneModule) {
  return page.locator(`${SIDEBAR_ENTRIES}[href="${lane.href}"]`)
}

/** The Studio shell is up and styled, and the sidebar shows the module's section and its entry. */
async function expectModuleInMenu(page: Page, lane: LaneModule): Promise<void> {
  await expect(page.locator(STUDIO_STYLE.shell)).toBeVisible()
  await expect(page.locator('html')).toHaveClass(STUDIO_CLASS)
  await expect(sectionHeading(page, lane)).toHaveCount(1)
  await expect(moduleEntry(page, lane)).toHaveCount(1)
  await expect(moduleEntry(page, lane)).toBeVisible()
  await expect(moduleEntry(page, lane)).toContainText(lane.name)
}

/** The module's own page: its name and its state, inside the Studio shell, with its entry active. */
async function expectModulePage(page: Page, lane: LaneModule, watch: PageWatch): Promise<void> {
  await expect(page).toHaveURL(new RegExp(`${lane.href}$`))
  await expectModuleInMenu(page, lane)
  await expect(moduleEntry(page, lane)).toHaveAttribute('aria-current', 'page')
  await expect(page.getByTestId(PAGE_TITLE)).toContainText(lane.name)
  await expect(page.getByTestId(MODULE_FACTS)).toContainText(lane.name)
  await expect(page.getByTestId(MODULE_STATE)).toHaveText(STATE_ON_LABEL)
  await expect(page.getByTestId(CANNOT_USE)).toHaveCount(0)
  expect(watch.pageErrors).toEqual([])
}

/** The text of a caught value, for the test's output. */
function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/**
 * Switches the module off and removes its package. Both calls always run; the errors they threw are
 * returned, not thrown, so the caller decides whether they fail the test.
 */
async function cleanUp(request: APIRequestContext, lane: LaneModule): Promise<string[]> {
  const problems: string[] = []
  for (const step of [switchModuleOff, removeModulePackage]) {
    try {
      await step(request, lane)
    } catch (error) {
      problems.push(messageOf(error))
    }
  }
  return problems
}

/** After a failed body a clean-up error goes to the test's output so the real failure stays the one reported; after a passing body it fails the test. */
async function finishCleanUp(request: APIRequestContext, lane: LaneModule, bodyPassed: boolean): Promise<void> {
  const problems = await cleanUp(request, lane)
  if (problems.length === 0) return
  if (bodyPassed) throw new Error(`Clean-up failed: ${problems.join('; ')}`)
  for (const problem of problems) test.info().annotations.push({ type: 'cleanup-failed', description: problem })
}

test('a module switched on has its section in the menu and its own page', { tag: '@modules' }, async ({ page, request }) => {
  const watch = watchPage(page)
  const lane = newLaneModule()
  let bodyPassed = false
  try {
    expectAddedOff(await addModulePackage(request, lane))
    await switchModuleOn(request, lane)
    await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)

    const first = menuAnswered(page)
    await page.goto(CORE_PATH)
    const served = await servedMenu(await first)
    expect(served.sections.map((section) => section.id), 'the server serves the module its section').toContain(lane.id)
    await expectModuleInMenu(page, lane)

    await moduleEntry(page, lane).click()
    await expectModulePage(page, lane, watch)

    await expect.poll(() => keptMenuText(page), { message: 'the browser keeps the menu with the module' }).toContain(lane.id)
    const again = menuAnswered(page)
    await page.reload()
    await servedMenu(await again)
    await expectModulePage(page, lane, watch)
    bodyPassed = true
  } finally {
    await finishCleanUp(request, lane, bodyPassed)
  }

  // Gone after a reload: the server no longer serves the section, the browser keeps the menu it served
  // (so the copy it drew first, which still had the module, has been replaced), and the sidebar drops it.
  const after = menuAnswered(page)
  await page.reload()
  const servedAfter = await servedMenu(await after)
  expect(servedAfter.sections.map((section) => section.id), 'the server no longer serves the section').not.toContain(lane.id)
  await expect.poll(() => keptMenuText(page), { message: 'the browser keeps the menu without the module' }).not.toContain(lane.id)
  await expect(page.locator(STUDIO_STYLE.shell)).toBeVisible()
  await expect(page.locator(SIDEBAR_ENTRIES).first()).toBeVisible()
  await expect(sectionHeading(page, lane)).toHaveCount(0)
  await expect(moduleEntry(page, lane)).toHaveCount(0)
  expect(watch.pageErrors).toEqual([])
})
