import type { Page } from '@playwright/test'
import { answerRead } from './answers'
import { hoursFromNow } from './sample'

// PRD-315 fix 1.9: Settings > Auto with everything Auto depends on ready, which is when "What Auto
// depends on" has nothing to ask for and folds. Auto's own settings are the real backend's.

const READY = 'ready'

/** `Readiness@1` (orchestrator/services/readiness): the server's six items. */
const READINESS = {
  v: 1,
  checked_at: hoursFromNow(0),
  items: [
    { id: 'core', label: 'Automatos', detail: 'Answers.', state: READY, needed_by: ['brief', 'voice', 'push', 'check_in'] },
    { id: 'model_route', label: 'Model', detail: 'Auto has a model it can call.', state: READY, needed_by: ['brief', 'check_in'] },
    { id: 'web_search', label: 'Web search', detail: 'Auto can search the web.', state: READY, needed_by: ['voice'] },
    { id: 'push', label: 'Phone notifications', detail: 'A phone can be reached.', state: READY, needed_by: ['push'] },
    { id: 'embeddings', label: 'Memory and knowledge search', detail: 'Search works.', state: READY, needed_by: ['check_in'] },
    { id: 'questions_channel', label: 'Questions', detail: 'Questions reach you here.', state: READY, needed_by: ['check_in'] },
  ],
} as const

/** `GET /api/heartbeat/orchestrator/history`: the last heartbeat, for the side column. */
const HEARTBEATS = {
  results: [{
    id: 1, status: 'success', tokens_used: 1_840, created_at: hoursFromNow(-2), actions_taken: [],
    findings: [{ check: 'llm_analysis', detail: 'Nine tickets finished since yesterday. Two approvals wait for a person.' }],
  }],
  total: 1,
} as const

/**
 * The page adds two rows of its own, for what this browser can do: open the microphone, and hear and read
 * aloud. A test browser may lack the speech parts, so they are stood in for before the page loads.
 */
async function giveTheBrowserSpeech(page: Page): Promise<void> {
  await page.addInitScript(() => {
    for (const name of ['webkitSpeechRecognition', 'speechSynthesis']) {
      if (!(name in window)) Object.defineProperty(window, name, { value: {}, configurable: true })
    }
  })
}

export async function answerAuto(page: Page): Promise<void> {
  await giveTheBrowserSpeech(page)
  await answerRead(page, '/api/readiness', READINESS)
  await answerRead(page, '/api/heartbeat/orchestrator/history', HEARTBEATS)
}
