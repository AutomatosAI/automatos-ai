import { expect, test, type APIRequestContext, type Page, type Response } from '@playwright/test'
import { chooseCoreStyle, STUDIO_STYLE } from '../support/hello-theme'
import {
  CLOSE_LABEL,
  COUNTS_ID,
  GLANCE_COUNTS_ID,
  GLANCE_PAGE_PATH,
  GLANCE_TITLE,
  GLANCE_TITLE_ID,
  INCIDENT_LABEL,
  LIST_ID,
  LIST_PAGE_ID,
  RECORD_ID,
  SEVERITY_LABEL,
  STATUS_CLOSED,
  STATUS_LABEL,
  STATUS_OPEN,
  SUMMARY_LABEL,
  TILE_ALL,
  TILE_OPEN,
  deleteLaneRecords,
  newRecordsLaneModule,
  pagePath,
  recordsPath,
} from '../support/module-records'
import {
  addModulePackage,
  expectAddedOff,
  keptMenuText,
  menuAnswered,
  removeModulePackage,
  servedMenu,
  switchModuleOff,
  switchModuleOn,
  type LaneModule,
} from '../support/modules'
import { watchPage, type PageWatch } from '../support/watch'

// PRD-288 Wave 3 (@modules): a module that keeps records and ships described pages, driven end to end in
// the browser. The throwaway package (support/module-records.ts) is added and switched on as the Wave 2
// spec does; then, under Studio, the spec opens the module's list page from its menu entry, makes a record
// through the form page, filters the list, closes the record with the declared action, reloads the page
// (the menu kept in the browser), and, as the workspace's manager (the local edition's operator is its
// owner), changes the page's columns, saves the workspace's version and goes back to the module's default.
// Pass or fail, the module's records are deleted, the module is switched off and its package removed.
//
// Since PRD-300 Wave 2 (US-221) a module's page is drawn by the dashboards' A2UI renderer. The package's three
// pages above stay in the old page format, which the server converts when it reads them; a fourth ships in
// A2UI form, and the spec opens it once to see it draw. A saved version is the A2UI message the editor holds.
//
// It changes the backend every other spec reads (the menu), so it carries the @modules tag: one worker,
// Chromium, after the main run.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const CORE_PATH = '/agents'
const STUDIO_CLASS = /\bstudio\b/
const SIDEBAR_ENTRIES = '.sh-side nav[aria-label="Main"] a.sh-item'
/** Lane D's test ids (WAVE3-INTERFACES.md). */
const DESCRIBED_PAGE = 'described-page'
const ROW_SELECTOR = '[data-testid^="dp-row-"]'
/** Lane E's test ids and names. */
const CHANGE_BAR = 'page-change-bar'
const EDITOR = 'page-editor'
const SOURCE = 'page-source'
const CHANGE_BUTTON = 'Change this page'
const SAVE_VERSION_BUTTON = 'Save this version'
const BACK_TO_DEFAULT_BUTTON = 'Back to the default'
const SOURCE_WORKSPACE = "Your workspace's version"
const SOURCE_DEFAULT = "The module's default"
const NEW_RECORD_LINK = `New ${INCIDENT_LABEL}`
const CHOSEN_SEVERITY = 'high'
/** A button that answers "no" in a confirmation, so the other one confirms. */
const DECLINE_NAME = /cancel|keep|dismiss/i
const CONFIRM_WINDOW_MESSAGE = 'the action asks for a confirmation or finishes'

/** A tile's text holds its count as a word of its own (the labels hold no digits). */
function countText(count: number): RegExp {
  return new RegExp(`(^|\\s)${count}(\\s|$)`)
}

function entryFor(page: Page, lane: LaneModule) {
  return page.locator(`${SIDEBAR_ENTRIES}[href="${lane.href}"]`)
}

function rows(page: Page) {
  return page.locator(ROW_SELECTOR)
}

function tile(page: Page, index: number) {
  return page.getByTestId(`dp-tile-${COUNTS_ID}-${index}`)
}

/** The next answer to `method` on exactly `pathname`; register it before the action that causes it. */
function answerTo(page: Page, method: string, pathname: string): Promise<Response> {
  return page.waitForResponse((response) => response.request().method() === method && new URL(response.url()).pathname === pathname)
}

/** The next answer to a POST that ends with `tail` under `prefix`. */
function answerToPostEnding(page: Page, prefix: string, tail: string): Promise<Response> {
  return page.waitForResponse((response) => {
    const { pathname } = new URL(response.url())
    return response.request().method() === 'POST' && pathname.startsWith(prefix) && pathname.endsWith(tail)
  })
}

/** The Studio shell is up and styled. */
async function expectStyled(page: Page): Promise<void> {
  await expect(page.locator(STUDIO_STYLE.shell)).toBeVisible()
  await expect(page.locator('html')).toHaveClass(STUDIO_CLASS)
}

/** The module's list page: styled shell, the page's own root, its menu entry active. */
async function expectListPage(page: Page, lane: LaneModule): Promise<void> {
  await expect(page).toHaveURL(new RegExp(`${lane.href}$`))
  await expectStyled(page)
  await expect(entryFor(page, lane)).toHaveAttribute('aria-current', 'page')
  await expect(page.getByTestId(DESCRIBED_PAGE)).toBeVisible()
}

/**
 * Confirms what an action asks. A native dialog is accepted by the handler the test registers; a dialog
 * drawn in the page is answered here with its button that is not a decline. Done when `isDone` is true.
 */
async function confirmIfAsked(page: Page, isDone: () => Promise<boolean>): Promise<void> {
  const dialog = page.getByRole('alertdialog').or(page.getByRole('dialog')).first()
  await expect.poll(async () => (await isDone()) || (await dialog.isVisible()), { message: CONFIRM_WINDOW_MESSAGE }).toBe(true)
  if (await isDone()) return
  await dialog.getByRole('button').filter({ hasNotText: DECLINE_NAME }).last().click()
}

/** Opens the module's list page from its menu entry, with the first count shown as 0. */
async function openFromMenu(page: Page, lane: LaneModule): Promise<void> {
  await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)
  const first = menuAnswered(page)
  await page.goto(CORE_PATH)
  await servedMenu(await first)
  await expectStyled(page)
  await entryFor(page, lane).click()
  await expectListPage(page, lane)
  await expect(tile(page, TILE_ALL)).toHaveText(countText(0))
  await expect(tile(page, TILE_OPEN)).toHaveText(countText(0))
}

/** The page the package ships in A2UI form draws: its heading and its count; then back to the list. */
async function expectA2uiPageDraws(page: Page, lane: LaneModule): Promise<void> {
  await page.goto(`${lane.href}/${GLANCE_PAGE_PATH}`)
  await expect(page.getByTestId(DESCRIBED_PAGE)).toBeVisible()
  await expect(page.getByTestId(`dp-${GLANCE_TITLE_ID}`)).toHaveText(GLANCE_TITLE)
  await expect(page.getByTestId(`dp-tile-${GLANCE_COUNTS_ID}-0`)).toHaveText(countText(0))
  await entryFor(page, lane).click()
  await expectListPage(page, lane)
}

/** Makes one record through the page's form; the record's own page opens with `summary` shown. Returns its id. */
async function makeRecord(page: Page, lane: LaneModule, summary: string): Promise<string> {
  await page.getByRole('link', { name: NEW_RECORD_LINK }).click()
  const form = page.getByTestId(DESCRIBED_PAGE)
  await expect(form).toBeVisible()
  await form.getByLabel(SUMMARY_LABEL, { exact: true }).fill(summary)
  await form.getByLabel(SEVERITY_LABEL, { exact: true }).selectOption(CHOSEN_SEVERITY)
  await form.getByLabel(STATUS_LABEL, { exact: true }).selectOption(STATUS_OPEN)
  const created = answerTo(page, 'POST', recordsPath(lane))
  await form.getByRole('button', { name: 'Save', exact: true }).click()
  expect((await created).status(), 'the module accepted the record').toBe(201)
  await expect(page).toHaveURL(new RegExp(`${lane.href}/incident\\?record=`))
  await expect(page.getByTestId(`dp-${RECORD_ID}`)).toContainText(summary)
  const id = new URL(page.url()).searchParams.get('record')
  expect(id, 'the address names the record').not.toBeNull()
  return id ?? ''
}

/** Back on the list: one row with its severity, the tiles say 1, and the status filter narrows the rows. */
async function expectListShowsRecord(page: Page, lane: LaneModule): Promise<void> {
  await entryFor(page, lane).click()
  await expectListPage(page, lane)
  await expect(rows(page)).toHaveCount(1)
  await expect(rows(page).first()).toContainText(CHOSEN_SEVERITY)
  await expect(tile(page, TILE_ALL)).toHaveText(countText(1))
  await expect(tile(page, TILE_OPEN)).toHaveText(countText(1))

  const filter = page.getByTestId(`dp-${LIST_ID}`).getByLabel(STATUS_LABEL, { exact: true })
  await filter.selectOption(STATUS_CLOSED)
  await expect(rows(page)).toHaveCount(0)
  await filter.selectOption(STATUS_OPEN)
  await expect(rows(page)).toHaveCount(1)
}

/** Opens the row and closes the record with its action; the list's open tile then says 0. */
async function closeRecord(page: Page, lane: LaneModule): Promise<void> {
  await rows(page).first().getByRole('link').click()
  const record = page.getByTestId(`dp-${RECORD_ID}`)
  await expect(record).toContainText(STATUS_OPEN)
  const ran = answerToPostEnding(page, recordsPath(lane), '/actions/close')
  await page.getByRole('button', { name: CLOSE_LABEL, exact: true }).click()
  await confirmIfAsked(page, async () => ((await record.textContent()) ?? '').includes(STATUS_CLOSED))
  expect((await ran).ok(), 'the module ran the action').toBe(true)
  await expect(record).toContainText(STATUS_CLOSED)

  await entryFor(page, lane).click()
  await expectListPage(page, lane)
  await expect(tile(page, TILE_ALL)).toHaveText(countText(1))
  await expect(tile(page, TILE_OPEN)).toHaveText(countText(0))
}

/** A full load of the list page with the menu kept in the browser: still styled, the menu and the row come back. */
async function reloadList(page: Page, lane: LaneModule): Promise<void> {
  await expect.poll(() => keptMenuText(page), { message: 'the browser keeps the menu with the module' }).toContain(lane.id)
  const again = menuAnswered(page)
  await page.reload()
  await servedMenu(await again)
  await expectListPage(page, lane)
  await expect(entryFor(page, lane)).toBeVisible()
  await expect(rows(page)).toHaveCount(1)
}

/** As the manager: take the Severity column off, save the workspace's version, then go back to the default. */
async function changeAndRestorePage(page: Page, lane: LaneModule): Promise<void> {
  const header = page.getByTestId(DESCRIBED_PAGE).getByRole('columnheader', { name: SEVERITY_LABEL })
  await expect(page.getByTestId(CHANGE_BAR)).toBeVisible()
  await expect(header).toBeVisible()
  await page.getByRole('button', { name: CHANGE_BUTTON }).click()
  const editor = page.getByTestId(EDITOR)
  await expect(editor).toBeVisible()
  await editor.getByRole('checkbox', { name: SEVERITY_LABEL, checked: true }).uncheck()

  const saved = answerTo(page, 'PUT', pagePath(lane, LIST_PAGE_ID, '/version'))
  await page.getByRole('button', { name: SAVE_VERSION_BUTTON }).click()
  expect((await saved).ok(), 'the module kept the workspace version').toBe(true)
  await expect(page.getByTestId(SOURCE)).toHaveText(SOURCE_WORKSPACE)
  await expect(header).toHaveCount(0)

  const removed = answerTo(page, 'DELETE', pagePath(lane, LIST_PAGE_ID, '/version'))
  const source = page.getByTestId(SOURCE)
  await page.getByRole('button', { name: BACK_TO_DEFAULT_BUTTON }).click()
  await confirmIfAsked(page, async () => ((await source.textContent()) ?? '').includes(SOURCE_DEFAULT))
  expect((await removed).ok(), 'the workspace version was removed').toBe(true)
  await expect(source).toHaveText(SOURCE_DEFAULT)
  await expect(header).toBeVisible()
}

/** The text of a caught value, for the test's output. */
function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Deletes the module's records, switches it off and removes its package. Every step runs; the errors come back. */
async function cleanUp(request: APIRequestContext, lane: LaneModule): Promise<string[]> {
  const problems: string[] = []
  for (const step of [deleteLaneRecords, switchModuleOff, removeModulePackage]) {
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

/** The whole flow, from the package being added to the page back on its default. */
async function runFlow(page: Page, request: APIRequestContext, lane: LaneModule, watch: PageWatch): Promise<void> {
  expectAddedOff(await addModulePackage(request, lane))
  await switchModuleOn(request, lane)
  await openFromMenu(page, lane)
  await expectA2uiPageDraws(page, lane)
  await makeRecord(page, lane, `Disk full ${lane.slug}`)
  await expectListShowsRecord(page, lane)
  await closeRecord(page, lane)
  await reloadList(page, lane)
  await changeAndRestorePage(page, lane)
  expect(watch.pageErrors, 'no page error was logged').toEqual([])
}

test('a module with records and described pages runs end to end', { tag: '@modules' }, async ({ page, request }) => {
  const watch = watchPage(page)
  page.on('dialog', (dialog) => {
    void dialog.accept()
  })
  const lane = newRecordsLaneModule()
  let bodyPassed = false
  try {
    await runFlow(page, request, lane, watch)
    bodyPassed = true
  } finally {
    await finishCleanUp(request, lane, bodyPassed)
  }
})
