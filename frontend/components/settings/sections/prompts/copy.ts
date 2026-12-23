/**
 * PRD-294 §4.8 (US-206, US-207) — the words of Settings → Prompts: the list, a prompt opened in place, Compare,
 * the test cases, a test run and its result, and the one reason dialog of Make live, Roll back and Reset.
 */
import type { PromptChange, PromptTestRoute, PromptTestRunSummary, PromptVersion } from '@/lib/api/system-prompts'

export { CANCEL } from '@/components/settings/parts/parts-copy'

/** What keeps working while the list could not be read. */
export const FAILED_DETAIL = 'This is a failed load, not an empty list. Every prompt keeps running as it is.'

// ===== The list =====
export const LIST_TITLE = 'Prompts'
export const LIST_LINE = 'Open a prompt to edit it, test a draft, or roll back.'
export const SEARCH_LABEL = 'Search prompts'
export const SEARCH_PLACEHOLDER = 'Search by name or what it does'
export const CATEGORY_LABEL = 'Category'
export const ALL_CATEGORIES = 'All'
export const NO_PROMPTS = 'No prompts are stored.'
export const NO_MATCH = 'No prompt matches.'
export const FILTERED_FAILED = 'The filtered list did not load. Nothing was changed.'
export const PROMPT_NOT_FOUND = 'That prompt was not found. Here is the list.'
export const HOW_TITLE = 'How versions work'
export const HOW_LINE =
  'A new version is a draft until it is made live. A draft can be tested beside the live version first. Making a version live, and rolling back, each ask for a reason that is kept with the version.'

export function categoryWords(category: string, count: number): string {
  return `${category} (${count})`
}
export function liveWords(number: number | null): string {
  return number === null ? 'No live version' : `Version ${number} live`
}
export function draftMark(number: number): string {
  return `Draft: version ${number}`
}
export function metaLine(category: string, versionCount: number): string {
  return `${category} · ${versionCount === 1 ? '1 version' : `${versionCount} versions`}`
}

// ===== A prompt opened in place =====
export const BACK_TO_LIST = 'Prompts'
export const TEXT_LABEL = 'Text'
export const NOTE_LABEL = 'Change note (optional)'
export const NAMES_LABEL = 'Names the code fills in'
export const NO_NAMES = 'The code fills in no names in this prompt.'
export const REFUSED_WORD = 'Refused'
export const EMPTY_TEXT = 'The text is empty. A prompt needs its text.'
export const VERSIONS_FAILED = 'The versions of this prompt did not load. Nothing was changed.'
export const SAVE_AS_DRAFT = 'Save as draft'
export const TEST = 'Test'
export const SEE_RUNNING_TEST = 'See the running test'
export const MAKE_LIVE = 'Make live'
export const COMPARE = 'Compare'
export const HIDE_COMPARE = 'Hide compare'
export const SAVE_FIRST = 'Save the text as a draft before you test it or make it live.'
export const NO_DRAFT_YET = 'Edit the text and save it as a draft to test it or make it live.'
export const VERSIONS_NOT_READ_YET = 'The draft is saved. Test and Make live wait until the versions are read again.'
/** Under the text of a workspace's own prompt that nobody has changed since versions began to be kept (PRD-307). */
export const NO_VERSION_YET_LINE = 'The words in use now. Saving makes a new draft; it never goes live on its own.'
export const VERSIONS_REREAD_FAILED =
  'The draft was saved, but the versions could not be read again, so the text shown is the one you saved. Test and '
  + 'Make live wait until the versions are read.'
/** The text's area in the section's draft: the Save bar and the leave question name it. */
export const TEXT_AREA = TEXT_LABEL

export function versionWords(number: number): string {
  return `Version ${number}`
}
export function editingFrom(number: number, state: string): string {
  return `From version ${number} (${state}). Saving makes a new draft; it never goes live on its own.`
}
/** Under a draft that is older than the words in use: they changed after it was saved. */
export function liveSince(number: number): string {
  return `Version ${number} went live after this draft was saved. Making the draft live takes its place.`
}

// ===== Versions =====
export const VERSIONS_TITLE = 'Versions'
export const VERSIONS_LINE = 'Newest first. Roll back returns to any earlier version.'
export const NOTHING_CHANGED_YET =
  'These words have not changed since versions began to be kept. The first change, or the first draft, keeps them as version 1.'
/** The closed card's line (PRD-315 1.15): "3 versions, version 12 live". */
export function versionsSummary(versions: readonly Pick<PromptVersion, 'version_number' | 'status'>[]): string {
  if (versions.length === 0) return 'No version yet'
  const live = versions.find((version) => version.status === 'active')
  const count = versions.length === 1 ? '1 version' : `${versions.length} versions`
  return live ? `${count}, version ${live.version_number} live` : `${count}, none live`
}
export const STATE_WORDS: Readonly<Record<PromptVersion['status'], string>> = {
  draft: 'Draft',
  active: 'Live',
  archived: 'Older',
}
export const ROLL_BACK = 'Roll back to this'
export const ROLL_BACK_CONFIRM = 'Roll back'
export const DELETE_DRAFT = 'Delete draft'
export const CLEAR_HARNESS_NOTE = 'Clear this note'
export const CLEAR_NOTE_CARD_COPY =
  'Any Approvals card already raised keeps its own copy, and more people can read Approvals than Settings, Prompts.'
export const HARNESS_AUTHOR = 'system:harness'
export const WITHOUT_TEST_MARK = 'Made live without a test'
/** Who did something when no person did: a seed, a re-test after a model change, HARNESS, a reset on upgrade. */
export const THE_SYSTEM = 'the system'
/** The id the server stores on a version the system saved. */
const SYSTEM_ID = 'system'

/**
 * Who did it, in words: the person's name; "the system" when no person did (no id, or the id "system"); null when
 * the person no longer exists (an id with no name), so nothing is said rather than a bare id.
 */
export function whoDid(name: string | null | undefined, id: string | number | null): string | null {
  if (name) return name
  return id === null || id === '' || id === SYSTEM_ID || id === HARNESS_AUTHOR ? THE_SYSTEM : null
}
export function byLine(who: string): string {
  return `by ${who}`
}
export function reasonLine(reason: string): string {
  return `Reason: ${reason}`
}
export function noteLine(note: string): string {
  return `Note: ${note}`
}
export function deleteDraftWords(number: number) {
  return {
    title: `Delete draft version ${number}?`,
    intro: 'This draft is removed:',
    changes: [`Version ${number} and its text are deleted.`, 'Live and older versions stay as they are.'],
    tickLabel: 'I understand that this draft is deleted.',
    confirmLabel: DELETE_DRAFT,
  }
}

export function clearHarnessNoteWords(number: number) {
  return {
    title: `Clear HARNESS’s note on version ${number}?`,
    intro: 'This clears HARNESS’s stored note and aim from this version:',
    changes: [
      `The note and aim on version ${number} are cleared.`,
      'The prompt text and version history stay as they are.',
      'Any Approvals card already raised keeps its own copy, and more people can read Approvals than Settings, Prompts.',
    ],
    tickLabel: 'I understand that the Approvals card keeps its own copy.',
    confirmLabel: CLEAR_HARNESS_NOTE,
  }
}

// ===== Compare =====
export const COMPARE_TITLE = 'Compare two versions'
export const COMPARE_LINE = 'Removed lines are struck through; added lines are underlined.'
export const COMPARE_FROM = 'From'
export const COMPARE_TO = 'To'
export const COMPARE_FAILED = 'These two versions could not be compared.'
export const REMOVED_WORD = 'Removed'
export const ADDED_WORD = 'Added'
export const NO_DIFFERENCE = 'The two versions have the same text.'

export function versionOption(version: Pick<PromptVersion, 'version_number' | 'status'>): string {
  return `Version ${version.version_number} (${STATE_WORDS[version.status]})`
}

// ===== Record and runs (side column) =====
export const FACTS_TITLE = 'Facts'
export const LIVE_FACT = STATE_WORDS.active
/** The live fact when no version is kept yet. */
export const WORDS_IN_USE = 'The words in use'
export const LAST_TEST_FACT = 'Last test'
export const NO_TEST_FOR_DRAFT = 'None for this draft'
export const NO_DRAFT = 'No draft'
export const RUNS_TITLE = 'Test runs'
export const NO_RUNS = 'No test has run on this prompt.'
export const RUNS_FAILED = 'The test runs did not load.'
export const RECORD_FAILED = 'The record of who made which version live, and why, did not load.'
const DELETED_DRAFT = 'A deleted draft'
/**
 * An earlier run, in the side column: "Version 13 · 4 December 2026 · by <name>"; a re-test of the live text
 * reads "Version 12, live · …".
 */
export function runLinkWords(number: number | null, liveRetest: boolean, day: string | null, who: string | null): string {
  const version = number === null ? DELETED_DRAFT : liveRetest ? besideWords(number) : versionWords(number)
  return [version, day, who && byLine(who)].filter(Boolean).join(' · ')
}
export const RESET_TITLE = 'Reset to default'
export const RESET_LINE = 'Makes the text the code ships with live at once, as a new version. Asks for a reason.'
export const RESET = RESET_TITLE

const ACTION_WORDS: Readonly<Record<PromptChange['action'], string>> = {
  make_live: 'Made live',
  roll_back: 'Rolled back',
  reset: 'Reset to default',
  harness: 'Proposed by HARNESS and made live',
  edit: 'Edited in place',
}

/** "Made live, replacing version 11 · 18 November 2026 · by <name>" (no "by" for a person who is gone). */
export function changeLine(
  change: Pick<PromptChange, 'action' | 'from_version' | 'made_by' | 'made_by_name'>, day: string | null,
): string {
  const replaced = change.from_version === null ? '' : `, replacing version ${change.from_version}`
  const who = whoDid(change.made_by_name, change.made_by)
  return [`${ACTION_WORDS[change.action]}${replaced}`, day, who && byLine(who)].filter(Boolean).join(' · ')
}

// ===== A test run =====
export const RUN_WORDS: Readonly<Record<PromptTestRunSummary['state'], string>> = {
  queued: 'Test queued',
  running: 'Test running',
  done: 'Tested',
  failed: 'Test did not finish',
}
export const RUN_NOT_FOUND = 'That test run was not found.'
export const RUN_LOADING = 'Reading the test run…'
export const RUN_READ_FAILED = 'The test run did not load.'
export const RUN_FOLLOW_STALLED =
  'The run could not be read again after several tries, so what is shown may be out of date. The run itself goes on.'
export const RUN_TITLE = 'Test result'
export const RUN_ACTIVE_LINE = 'The run is under way. This page reads it again by itself.'
export const CASES_TITLE_RESULT = 'Cases'
export const CASES_RESULT_LINE = 'Changed answers first.'
export const CHANGED = 'Changed'
export const SAME = 'Same'
export const LIVE_ANSWER = 'live'
export const DRAFT_ANSWER = 'draft'
export const DIFF_LEGEND = 'Struck through: only in the live answer. Underlined: only in the draft’s.'
export const PASSED = 'Passed'
export const FAILED = 'Failed'
export const ANSWER_CUT_OFF = "The answer was cut off at the model's output limit."
export const NO_LIVE_ANSWER = 'No answer from the live version.'
export const INPUT_TITLE = 'Input'
export const THIS_TEST = 'This test'
export const WHAT_NEXT = 'What next'
export const WHAT_NEXT_LINE = 'Making the draft live asks for a reason first.'
export const UNSAVED_TEXT_FIRST =
  'The text has changes not yet saved, so this version is not the one you are editing. Keep editing to save or discard them first.'
export const KEEP_EDITING = 'Keep editing'
export const STAT_CASES = 'cases ran'
export const STAT_CHANGED = 'answers changed'
export const STAT_SAME = 'answers the same'
export const COST_FACT = 'Cost'
export const RAN_FACT = 'Ran'
export const DRAFT_FACT = STATE_WORDS.draft
export const BESIDE_FACT = 'Beside'
export const VERSION_FACT = 'Version'
export const STARTED_BY_FACT = 'Started by'
export const STAT_PASSED = 'cases passed'
export const STAT_FAILED = 'cases failed'
export function besideWords(number: number): string {
  return `Version ${number}, live`
}
/** A re-test of the live text on the model it runs on now (after a model change, or HARNESS's own test). */
export function liveRetestLine(number: number | null, name: string, route: string): string {
  return `Version ${number ?? '?'} of ${name}, the live one, tested again on ${route}.`
}
export function liveTotals(run: Pick<PromptTestRunSummary, 'draft_passed' | 'draft_failed'>): string {
  return `Live version: ${run.draft_passed} passed, ${run.draft_failed} failed.`
}
export function startedByLine(who: string): string {
  return `Started ${byLine(who)}.`
}
/** A run of a version's text while it was live, against itself: named so, never as a draft beside live. */
export const LIVE_RETEST_WORD = 'Re-test while live'

const CHECK_WORDS = { must_contain: 'Must contain', must_not_contain: 'Must not contain', expectation: 'Expected' } as const

export function checkWords(check: keyof typeof CHECK_WORDS, text: string): string {
  return `${CHECK_WORDS[check]}: ${text}`
}
export function runTotals(run: Pick<PromptTestRunSummary, 'draft_passed' | 'draft_failed' | 'live_passed' | 'live_failed'>): string {
  return `Draft: ${run.draft_passed} passed, ${run.draft_failed} failed. Live: ${run.live_passed} passed, ${run.live_failed} failed.`
}
export function runResultWords(run: Pick<PromptTestRunSummary, 'state' | 'draft_passed' | 'cases_run'>): string {
  if (run.state !== 'done') return RUN_WORDS[run.state]
  return `${RUN_WORDS.done}: ${run.draft_passed} of ${run.cases_run} cases passed`
}
export function answerHeading(number: number | null, which: string): string {
  return number === null ? which : `Version ${number} · ${which}`
}
export function runLine(draft: number | null, live: number | null, name: string): string {
  return `Version ${draft ?? '?'} of ${name}, run beside version ${live ?? '?'}, the live one.`
}
export function routeWords(route: PromptTestRoute): string {
  return [route.service, route.provider, route.model].filter((part): part is string => Boolean(part)).join(' · ')
}

// ===== Starting a test =====
export const START_TITLE = 'Test this draft?'
export const START = 'Start the test'
export const ESTIMATE_LOADING = 'Working out what the run takes…'
export const ESTIMATE_FAILED = 'The run could not be estimated.'
export const NO_COST_YET = 'No estimate yet'
export const ESTIMATE_CASES = 'Cases to run'
export const ESTIMATE_CALLS = 'Model calls'
export const ESTIMATE_COST = 'Cost, about'
export const ESTIMATE_ROUTE = 'Answers from'
export const ESTIMATE_JUDGE = 'Judged by'
export const START_FAILED = 'The test did not start. Try again in a moment.'

const BOOKED_ON_THE_INSTALL = 'booked as the install’s own cost'
const PAID_BY_THE_WORKSPACE = 'paid by this workspace, inside its spending limits'

/** `ownPrompt`: a workspace's own prompt, whose tests the workspace pays for (PRD-307). */
export function startLine(number: number, ownPrompt = false): string {
  const paid = ownPrompt ? PAID_BY_THE_WORKSPACE : BOOKED_ON_THE_INSTALL
  return `Each case runs twice, once with version ${number} and once with the live version. This spends model tokens, ${paid}.`
}
export function callsWords(answers: number, judges: number, total: number): string {
  return `${total} (${answers} answers, at most ${judges} judgements)`
}

// ===== Test cases =====
export const CASES_TITLE = 'Test cases'
export const CASES_LINE = 'Each test runs every case. A case needs at least one check.'
export const NO_CASES = 'This prompt has no test cases yet.'
export const CASES_FAILED = 'The test cases did not load.'
/** The closed card's line (PRD-315 1.15): "6 cases". */
export function casesSummary(count: number): string {
  if (count === 0) return 'No test cases yet'
  return count === 1 ? '1 case' : `${count} cases`
}
export const ADD_CASE = 'Add a case'
export const EDIT = 'Edit'
export const DELETE = 'Delete'
export const SAVE_CASE = 'Save case'
export const CASE_NAME = 'Name'
export const CASE_INPUT = INPUT_TITLE
/** The values a case of a workspace's own prompt gives (PRD-307); any other is a name the step's words read. */
const CASE_INPUT_LABELS: ReadonlyMap<string, string> = new Map([
  ['message', 'The message the agent answers'],
  ['input', 'What the run was given'],
  ['previous_steps', 'What the earlier steps answered'],
])
export function caseInputLabel(name: string): string {
  return CASE_INPUT_LABELS.get(name) ?? `{${name}}`
}
export const CASE_MUST_CONTAIN = 'Must contain (one per line)'
export const CASE_MUST_NOT_CONTAIN = 'Must not contain (one per line)'
export const CASE_EXPECTATION = 'Expectation (one sentence a judge reads)'
export const STARTER_MARK = 'Starter case'
export const NEEDS_A_CHECK = 'Give the case a name and at least one check.'
export const FINISH_CASE_FIRST = 'Save or cancel the case you are writing before you open another.'
export const CASE_NOT_SAVED = 'The case was not saved. Try again in a moment.'
export const CASE_NOT_DELETED = 'The case was not deleted. Try again in a moment.'

export function checksCount(count: number): string {
  return count === 1 ? '1 check' : `${count} checks`
}
export function deleteCaseWords(name: string) {
  return {
    title: `Delete the case “${name}”?`,
    intro: 'This test case is removed:',
    changes: ['Later tests no longer run it.', 'Earlier test results keep their answers.'],
    tickLabel: 'I understand that this case is deleted.',
    confirmLabel: DELETE,
  }
}

// ===== The reason dialog =====
export const REASON_LABEL = 'Reason'
export const REASON_HELP = 'One line. It is kept with the version. Roll back asks the same way.'
export const NOT_CHANGED = 'Nothing was changed. Try again in a moment.'
export const NO_TEST_RUN = 'There is no test run on this version. It is recorded as made live without a test, with your reason.'
export const NOT_FINISHED_NOTE = 'That run has not finished, so this is recorded as made live without a test, with your reason.'

/** Where the install makes a version live only after a passing test (PRD-307): no test yet, one under way, or a failed one. */
export const NEEDS_A_PASSING_TEST =
  'There is no test run on this version. On this install a version goes live only after a test in which every case passed, so test this draft first.'
export const NOT_FINISHED_YET =
  'That run has not finished. On this install a version goes live only after a test in which every case passed.'
export const NOT_PASSED =
  'On this install a version goes live only after a test in which every case passed, and in this one a case failed.'

export function reasonCount(length: number, max: number): string {
  return `${length} / ${max}`
}
export function makeLiveTitle(number: number): string {
  return `Make version ${number} live?`
}
export function makeLiveLine(number: number, live: number | null): string {
  return live === null
    ? `Version ${number} goes live at once.`
    : `Version ${number} replaces version ${live} at once. Version ${live} is kept and can be rolled back to.`
}
export function rollBackTitle(number: number): string {
  return `Roll back to version ${number}?`
}
export function rollBackLine(number: number, live: number | null): string {
  return live === null ? `Version ${number} goes live again at once.` : `Version ${number} replaces version ${live} at once.`
}
export const RESET_DIALOG_TITLE = 'Reset this prompt to its default?'
export const RESET_DIALOG_LINE = 'The text the code ships with is saved as a new version and goes live at once. Every earlier version is kept.'
/**
 * "Latest test on 4 December 2026, by the system: Tested: 5 of 6 cases passed. Draft: …"; a re-test of the text
 * while it was live gives that version's own totals only.
 */
export function latestRunLine(run: PromptTestRunSummary, day: string | null, who: string | null, liveRetest: boolean): string {
  const when = day ? ` on ${day}` : ''
  const by = who ? `, ${byLine(who)}` : ''
  const totals = liveRetest ? liveTotals(run) : runTotals(run)
  return `${liveRetest ? LIVE_RETEST_WORD : 'Latest test'}${when}${by}: ${runResultWords(run)}. ${totals}`
}
