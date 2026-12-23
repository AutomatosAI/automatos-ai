import fs from 'fs'
import path from 'path'
import type { Page } from '@playwright/test'
import { readScroller, settledScroller, type Size } from './measure'

// PRD-315 section 6: a picture of every page the length spec opens, light and dark, whether the page
// passes or not. CI keeps them as the page-pictures artifact, so a person can look at every page of a
// pull request without running it. Beside them, lengths.md holds the length of each page.

const PICTURES_DIR = path.resolve(__dirname, '..', '..', 'page-pictures')
const LENGTHS_FILE = path.join(PICTURES_DIR, 'lengths.md')
const LENGTHS_HEAD = '| Page | Screens | Limit |\n|---|---|---|\n'
const TONES = ['light', 'dark'] as const
/** Browsers refuse a picture much taller than this. */
const TALLEST_PX = 12_000
/** A page may grow with its window (a column as tall as the box); it is fitted at most this many times. */
const FITS = 3
/** Rounding between a box's drawn size and its content's. */
const ROUNDING_PX = 1

/** The menu's tone setting (next-themes, components/providers.tsx), and its choice to follow the system. */
const TONE_SETTING = { key: 'automatos-theme', value: 'system' } as const

/** Makes the page follow the system's tone, which a picture then sets. Call it before the page is opened. */
export async function followSystemTone(page: Page): Promise<void> {
  await page.addInitScript(({ key, value }) => window.localStorage.setItem(key, value), TONE_SETTING)
  await page.emulateMedia({ colorScheme: 'dark' })
}

/** Makes the window tall enough to show the whole page, for a page that scrolls inside a box. */
async function fitWindow(page: Page, size: Size): Promise<void> {
  let height = size.height
  for (let fit = 0; fit < FITS; fit += 1) {
    const { content, shown } = await readScroller(page)
    const hidden = content - shown
    if (hidden <= ROUNDING_PX || height >= TALLEST_PX) return
    height = Math.min(height + hidden, TALLEST_PX)
    await page.setViewportSize({ width: size.width, height })
    await settledScroller(page)
  }
}

/**
 * Saves the whole page as page-pictures/<name>-light.png and <name>-dark.png, then gives the window its
 * size back.
 */
export async function takePictures(page: Page, name: string, size: Size): Promise<void> {
  await fitWindow(page, size)
  for (const tone of TONES) {
    await page.emulateMedia({ colorScheme: tone })
    await page.waitForFunction((wanted) => document.documentElement.classList.contains(wanted), tone)
    await page.screenshot({
      path: path.join(PICTURES_DIR, `${name}-${tone}.png`),
      type: 'png', fullPage: true, scale: 'css', animations: 'disabled', caret: 'hide',
    })
  }
  await page.setViewportSize({ width: size.width, height: size.height })
}

/** Adds the page's row to lengths.md, which the workflow shows on the run's summary page. */
export function recordLength(name: string, screens: number, limit: number): void {
  fs.mkdirSync(PICTURES_DIR, { recursive: true })
  if (!fs.existsSync(LENGTHS_FILE)) fs.writeFileSync(LENGTHS_FILE, LENGTHS_HEAD)
  fs.appendFileSync(LENGTHS_FILE, `| ${name} | ${screens.toFixed(2)} | ${limit.toFixed(1)} |\n`)
}
