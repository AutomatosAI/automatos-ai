/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the words of a dashboard tile Auto draws in the chat: the card, its
 * figures, the notice for whoever may not see it, "Add to a dashboard" and the question before a waiting draft is
 * replaced. Plain, short, no exclamation marks; the canonical terms (Auto).
 */
import { FEEDS_MAX } from '@/lib/a2ui/limits'

/** The small label over the card's title. */
export const CHAT_CARD_LABEL = 'Dashboard tile'
/** Drawn instead of the card for someone who is not an owner or admin, or while dashboards are off (one line). */
export const CHAT_CARD_NOTICE = 'Charts in the chat are shown to workspace owners and admins while dashboards are on.'
/** While the figures are read. */
export const READING_THE_FIGURES = 'Reading the figures'
/** Before the card comes into view. */
export const FIGURES_WHEN_SHOWN = 'The figures are read when the tile is shown.'
/** A card that reads a connected app, a day after the reply: it reads on a press. */
export const FIGURES_ON_ASKING = 'This tile reads a connected app. Its figures are read when you ask.'
export const SHOW_THE_FIGURES = 'Show the figures'
export const TRY_AGAIN = 'Try again'

/** The card's picker. */
export const ADD_TO_A_DASHBOARD = 'Add to a dashboard'
export const LOADING_YOUR_DASHBOARDS = 'Loading your dashboards'
export const DASHBOARDS_NOT_READ = 'Your dashboards could not be read.'
/** A dashboard that could not be read when the tile was added to it. */
export const DASHBOARD_NOT_READ = 'That dashboard could not be read. Nothing was changed.'

/** The question before a draft held elsewhere is replaced. */
export const REPLACE_HELD_TITLE = 'Replace the waiting draft?'
export const REPLACE_HELD_LINE = 'A draft that is not saved is waiting. Adding this tile replaces it.'
export const KEEP_THE_DRAFT = 'Keep the draft'
export const REPLACE_IT = 'Replace it'

/** Why a tile cannot be added to a dashboard. */
export const NO_VERSION_SHOWN = 'That dashboard has no version shown yet, so a tile cannot be added to it.'
export const NOT_A_CARD = 'This card holds no tile to add.'
export const TOO_MANY_FEEDS = `A dashboard can read at most ${FEEDS_MAX} sources.`
