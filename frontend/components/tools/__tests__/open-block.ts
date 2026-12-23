/**
 * PRD-315 4.3 — for the tests of one developer block: the page holds each block's state and whether it is open
 * (use-developer-blocks.ts), so a test of the block alone gives it both.
 */
import type { CardOpening } from '@/components/shared/fold/use-card-state'

export const OPEN: CardOpening = { open: true, onOpenChange: () => {} }

/** The name of the button that stands for the page's Add menu. */
export const PAGE_ADD = 'Add, from the page'
