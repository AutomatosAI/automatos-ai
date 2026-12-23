import type { Page } from '@playwright/test'
import { chooseCoreStyle, STUDIO_STYLE } from '../hello-theme'
import { answerRead } from './answers'
import type { Size } from './measure'
import { followSystemTone } from './pictures'
import { AGENTS_ANSWER } from './sample'

// PRD-315 section 6: how the @lengths specs open a page: in Studio, with a busy workspace's data.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
export const DESKTOP: Size = { width: 1440, height: 900 }
export const PHONE: Size = { width: 390, height: 844 }
/** Opening, waiting for the page to stand still and two pictures. */
export const PAGE_TIMEOUT_MS = 90_000

/** A page that is opened with sample data. */
export interface SamplePage {
  /** The name of its pictures. */
  readonly name: string
  /** What a report calls it. */
  readonly title: string
  readonly path: string
  readonly giveData: (page: Page) => Promise<void>
  /** Waits for the page's own cards, with the sample data in them. */
  readonly expectDrawn: (page: Page) => Promise<void>
}

interface Opening {
  readonly size: Size
  /** An address inside the page, such as `#model-limit`. */
  readonly hash?: string
}

/** The sample data every page gets: the agents, which the menu and the pickers read. */
async function answerShell(page: Page): Promise<void> {
  await answerRead(page, '/api/agents', AGENTS_ANSWER)
}

/** Opens the page in Studio with its sample data, and waits until its own cards are drawn. */
export async function openPage(page: Page, target: SamplePage, { size, hash = '' }: Opening): Promise<void> {
  await page.setViewportSize(size)
  await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)
  await followSystemTone(page)
  await answerShell(page)
  await target.giveData(page)
  await page.goto(`${target.path}${hash}`)
  await target.expectDrawn(page)
}
