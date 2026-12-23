/** PRD-315 D6 — the two review queues of the install's operators, and the name of each page. */
export interface ReviewQueue {
  readonly href: string
  readonly label: string
  /** What waits there, in one line. */
  readonly line: string
}

export const THEME_REVIEW_QUEUE: ReviewQueue = {
  href: '/admin/themes', label: 'Theme Review Queue', line: 'Themes sent to the Marketplace that wait for a review.',
}
export const PLUGIN_REVIEW_QUEUE: ReviewQueue = {
  href: '/admin/plugins', label: 'Plugin Approval Queue', line: 'Plugins sent to the Marketplace that wait for an answer.',
}

export const REVIEW_QUEUES: readonly ReviewQueue[] = [THEME_REVIEW_QUEUE, PLUGIN_REVIEW_QUEUE]
