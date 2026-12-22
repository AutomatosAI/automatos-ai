import type { Page } from '@playwright/test'
import { fulfillBackendJson } from '../backend-route'

// PRD-315 fix 6.7: the Brand kit is the real backend's, whose cards start closed whatever they hold. Only the brand
// board is answered here: the backend prints it as a picture, which can take longer than the page may be waited for,
// and the page draws the same A4 sheet while it waits as when there is none.

const BOARD_PATH = '/api/documents/brand-kit/board'
const NOT_FOUND = 404

export async function answerBrandBoard(page: Page): Promise<void> {
  await page.route((url) => url.pathname === BOARD_PATH, (route) => fulfillBackendJson(route, NOT_FOUND, { detail: 'No board in this check.' }))
}
