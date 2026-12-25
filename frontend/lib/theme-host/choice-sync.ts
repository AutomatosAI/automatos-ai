/**
 * PRD-261 A-02c (PA-12) — the theme choice: the server holds it, the `automatos-style` cookie is
 * its first-paint cache.
 *
 * - Choosing (the theme menu, ⌘K): `useChooseStyle` stores the pick with `PUT /api/themes/choice`
 *   ('classic' | 'studio' | an install id) and writes the cookie. Classic and Studio apply at
 *   once; an installed theme is stored first, then the page reloads into it (PA-13: its first
 *   paint comes from the server). A refused or failed PUT puts the tab and the cookie back on the
 *   style it had, unless a newer pick has replaced it. Picks are stored one at a time, in the order
 *   they were made, and only the newest is applied: an installed theme picked and then left for
 *   another style, the one still showing included, is never reloaded into. An install whose version
 *   this member has not opted in to is never stored here: it goes to the chooser Settings shares
 *   (components/settings/themes/choose-install.tsx), which opens the opt-in dialog and stores the
 *   choice only once the server recorded the opt-in; cancelling it leaves the style as it was.
 * - Checking (`ThemeChoiceSync`, mounted inside the workspace and query providers): once per
 *   workspace and tab, and again each time the tab comes back to a workspace from another,
 *   `GET /api/themes/active`. A server choice that differs from this tab's style rewrites the
 *   cookie; an installed one reloads the page, at most once per check (R16: the guard is in
 *   sessionStorage, and with no sessionStorage the tab never reloads). Safe mode asks nothing. The
 *   appearance-defaults step (ui-style-context.tsx) ran at mount, before any workspace was known, so
 *   a server choice always lands after it. An answer is dropped when a pick was made while it was in
 *   flight, or when the tab left the installed theme it was on (the host's three-failure revert to
 *   Studio, A-04c): the answer can only name the choice the server held before, and following it
 *   would reload straight back into the failing theme.
 * - The answer's `source` says where its choice came from: the member's stored choice, the
 *   workspace default, or Studio's fallback. With no stored choice (`default` or `fallback`), a
 *   tab on anything but Studio holds a pick only its cookie knows (made before PA-12): the tab's first
 *   check PUTs that style as the member's choice instead of following the default, so a workspace
 *   default never overrides it. A tab on Studio, the build's own default, follows the default. A
 *   refused PUT (members may not choose, the install is gone) follows the server as below. Coming
 *   from another workspace, for the first time or again, the tab's style is that workspace's, so it is
 *   never stored: the tab follows the server's answer, Studio included.
 * - Without `source` (a backend before it), 'studio' is both a stored Studio and "no choice, no
 *   default"; so a server Studio never moves a tab off Classic (a pick made before PA-12). It does
 *   move a tab off an installed theme, which only the server can give. Any other server choice
 *   wins; one this build does not know (a builtin theme's, since A-19f1) moves nothing.
 * - The installs (`/api/themes/installed`) are asked for only once the theme menu or ⌘K needs
 *   them (`wantInstalledThemes` / `useWantInstalledThemes`), never in safe mode; until then the
 *   menu shows what Settings › Appearance already fetched, if anything.
 * - The menu's entries (`themeChoiceEntries`): the workspace's installs as `theme:install:<id>`,
 *   "Private · opt in first" while this member has not opted in to its version (choosing it asks
 *   first), else "Signed by Automatos" when an active Automatos key verifies its signature, else
 *   "Private · not reviewed" when unreviewed: the same rule as its row in Settings › Appearance
 *   (C-05k). No theme is compiled into the app (A-19f1).
 */
import { createElement, useCallback, useContext, useEffect, useRef, useSyncExternalStore } from 'react'
import { defaultContext } from '@tanstack/react-query'
import { toast } from 'sonner'

import { useChooseInstallOptional, type ChooseInstall } from '@/components/settings/themes/choose-install'
import {
  PRIVATE_NOT_REVIEWED,
  PRIVATE_OPT_IN_FIRST,
  SIGNED_BY_AUTOMATOS,
  isDisabled,
  isPrivateNotReviewed,
  isSignedByAutomatos,
  needsOptIn,
  themeName,
} from '@/components/settings/themes/theme-labels'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { persistUiStyle, useUiStyleOptional, type UiStyleContextValue } from '@/contexts/ui-style-context'
import { choiceOf, choiceSourceOf, themeQueryKeys, useInstalledThemes } from '@/hooks/use-installed-themes'
import { apiClient, type InstalledTheme } from '@/lib/api-client'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { createLookOutbox } from '@/lib/theme-host/looks/state'
import { isInstalledThemeStyle, themeRefOf, themeStyleOf } from '@/lib/theme-host/registry'
import type { UiStyle } from '@/lib/theme-host/registry-types'
import { isSafeModeRequested, safeSessionStorage } from '@/lib/theme-host/safe-mode'
import { DEFAULT_UI_STYLE } from '@/lib/ui-style'

const LOG_PREFIX = '[theme-choice]'
const INSTALL_REF_PREFIX = 'install:'
export const CHOICE_NOT_SAVED = 'Your theme choice was not saved.'
const CORE_STYLES: ReadonlySet<string> = new Set(['classic', 'studio'])

/** This tab's record of the check, per workspace: checked, or checked and reloaded once. */
export const CHOICE_CHECK_KEY_PREFIX = 'automatos-theme-choice:'
const CHECKED = 'checked'
const RELOADED = 'reloaded'
/**
 * The workspace this tab checked last: its style is that workspace's until another check. A sign-out writes an id
 * no workspace has (lib/auth/client-session-cleanup.ts), so the next sign-in follows the server.
 */
const CHOICE_WORKSPACE_KEY = 'automatos-theme-choice-workspace'

// ============= CHOICE ↔ STYLE =============

/** The body of PUT /api/themes/choice for a style. */
export function choiceOfStyle(style: UiStyle): string {
  const ref = themeRefOf(style)
  if (ref === null) return style
  return ref.startsWith(INSTALL_REF_PREFIX) ? ref.slice(INSTALL_REF_PREFIX.length) : ref
}

/** The style a server choice names, or null for one this build does not know (a builtin theme's, since A-19f1). */
export function styleOfChoice(choice: string | null): UiStyle | null {
  if (choice === null) return null
  if (CORE_STYLES.has(choice)) return choice as UiStyle
  const installed = themeStyleOf(`${INSTALL_REF_PREFIX}${choice}`)
  return isInstalledThemeStyle(installed) ? installed : null
}

/**
 * True when the server holds no choice for this member (`source` default or fallback) and the tab
 * is on a style of its own that the answer does not name: the first check stores the tab's style.
 * Studio is the build's default, not a pick, so a tab on it follows the workspace default.
 */
export function storesTabStyle(current: UiStyle, active: unknown): boolean {
  const source = choiceSourceOf(active)
  if (source === null || source === 'choice' || current === DEFAULT_UI_STYLE) return false
  return styleOfChoice(choiceOf(active)) !== current
}

/**
 * The style this tab should move to after the server's answer, or null to stay. A server Studio
 * moves a tab only off an installed theme (one the server no longer gives this member, such as an
 * uninstalled one); off any other style it may only mean the server holds no choice (the header).
 */
export function reconcileTarget(current: UiStyle, active: unknown): UiStyle | null {
  const target = styleOfChoice(choiceOf(active))
  if (target === null || target === current) return null
  if (target === DEFAULT_UI_STYLE && !isInstalledThemeStyle(current)) return null
  return target
}

/**
 * The style for a workspace this tab comes to from another one: what the server answers, whatever the
 * tab shows. An answer with no `source` can't tell a stored Studio from no choice, so it is read as
 * at the tab's first check.
 */
export function arrivalTarget(current: UiStyle, active: unknown): UiStyle | null {
  if (choiceSourceOf(active) === null) return reconcileTarget(current, active)
  const target = styleOfChoice(choiceOf(active))
  return target === current ? null : target
}

// ============= THE MENU'S ENTRIES =============

export interface ThemeChoiceEntry {
  readonly style: UiStyle
  readonly name: string
  readonly kind: 'core' | 'installed'
  /**
   * 'Private · opt in first' for a version this member has not opted in to, else 'Signed by
   * Automatos' for a verified signature, else 'Private · not reviewed' for an unreviewed install; else null.
   */
  readonly note: string | null
}

/** Classic and Studio, as ⌘K lists them before the themes (the menu draws its own, with icons). */
export const CORE_STYLE_CHOICES: readonly ThemeChoiceEntry[] = [
  { style: 'classic', name: 'Classic', kind: 'core', note: null },
  { style: 'studio', name: 'Studio', kind: 'core', note: null },
]

/**
 * The install's note: that choosing it asks for the opt-in first, else its trust note as its Settings
 * row badges it (a verified signature stands in place of not reviewed).
 */
function installNote(install: InstalledTheme): string | null {
  if (needsOptIn(install)) return PRIVATE_OPT_IN_FIRST
  if (isSignedByAutomatos(install)) return SIGNED_BY_AUTOMATOS
  return isPrivateNotReviewed(install) ? PRIVATE_NOT_REVIEWED : null
}

function installedEntry(install: InstalledTheme): ThemeChoiceEntry | null {
  const style = themeStyleOf(`${INSTALL_REF_PREFIX}${install.installId}`)
  if (!isInstalledThemeStyle(style)) return null
  return { style, name: themeName(install), kind: 'installed', note: installNote(install) }
}

/**
 * The themes the menu and ⌘K offer, after Classic and Studio: the workspace's installs. A
 * disabled (withdrawn) install is not offered.
 */
export function themeChoiceEntries(installs: readonly InstalledTheme[]): ThemeChoiceEntry[] {
  return installs
    .filter((install) => !isDisabled(install))
    .map(installedEntry)
    .filter((entry): entry is ThemeChoiceEntry => entry !== null)
}

/** Every style ⌘K can switch to: Classic, Studio, then `themeChoiceEntries`. */
export function styleChoices(installs: readonly InstalledTheme[]): ThemeChoiceEntry[] {
  return [...CORE_STYLE_CHOICES, ...themeChoiceEntries(installs)]
}

// ============= THE TAB'S CHECK =============

/** Workspaces this document has checked (or is checking): one GET each, even with no sessionStorage. */
const checkedInThisDocument = new Set<string>()
/** The workspace this document shows; null until the first one is known. */
let workspaceShown: string | null = null
/** Picks made in this document; a check answered after a pick is dropped (the pick is newer). */
let picksMade = 0
/** The installed theme picked last, while the server has not stored it yet: the tab still shows the style before it. */
let awaitedStyle: UiStyle | null = null
/** The picks' saves, one at a time and in order, so the server keeps the newest. */
let choiceOutbox = createLookOutbox()

/** Whether the menu or ⌘K has asked for the installs in this document. */
let installsWanted = false
const installsWantedListeners = new Set<() => void>()

/** What this document checked, forgotten; sessionStorage keeps the tab's record. */
function forgetChecksInThisDocument(): void {
  checkedInThisDocument.clear()
  workspaceShown = null
}

/** Tests only: a new document (a reload) starts with none of this one's checks, picks or wants. */
export function forgetChecksInThisDocumentForTests(): void {
  forgetChecksInThisDocument()
  picksMade = 0
  awaitedStyle = null
  choiceOutbox = createLookOutbox()
  installsWanted = false
}

/**
 * The theme menu (on open) and ⌘K (on open) call this when they need the workspace's installs:
 * ThemeChoiceSync then fetches them, once, outside safe mode.
 */
export function wantInstalledThemes(): void {
  if (installsWanted) return
  installsWanted = true
  installsWantedListeners.forEach((listener) => listener())
}

/** `wantInstalledThemes` from a component, once `when` is true (a menu or dialog open). */
export function useWantInstalledThemes(when = true): void {
  useEffect(() => {
    if (when) wantInstalledThemes()
  }, [when])
}

function subscribeInstallsWanted(listener: () => void): () => void {
  installsWantedListeners.add(listener)
  return () => {
    installsWantedListeners.delete(listener)
  }
}

const installsWantedNow = (): boolean => installsWanted
const installsWantedOnServer = (): boolean => false

function inSafeMode(): boolean {
  return typeof window !== 'undefined' && isSafeModeRequested(window.location.search, safeSessionStorage())
}

function checkKey(workspaceId: string): string {
  return `${CHOICE_CHECK_KEY_PREFIX}${workspaceId}`
}

/** What this tab kept under `key`; null when nothing, or when it can't be read. */
function tabRecord(key: string): string | null {
  try {
    return safeSessionStorage()?.getItem(key) ?? null
  } catch (error) {
    console.warn(LOG_PREFIX, 'the tab could not read its theme check', error)
    return null
  }
}

function checkedInThisTab(workspaceId: string): boolean {
  return checkedInThisDocument.has(workspaceId) || tabRecord(checkKey(workspaceId)) !== null
}

/** Whether the tab showed another workspace last: in this document, or (after a reload) in the one before it. */
function comesFromAnother(workspaceId: string): boolean {
  const last = workspaceShown ?? tabRecord(CHOICE_WORKSPACE_KEY)
  return last !== null && last !== workspaceId
}

/** Records the check for this tab; true only when sessionStorage kept it (the reload guard, R16). */
function recordCheck(workspaceId: string, value: string): boolean {
  checkedInThisDocument.add(workspaceId)
  const storage = safeSessionStorage()
  if (storage === null) return false
  try {
    storage.setItem(checkKey(workspaceId), value)
    storage.setItem(CHOICE_WORKSPACE_KEY, workspaceId)
    return storage.getItem(checkKey(workspaceId)) === value && storage.getItem(CHOICE_WORKSPACE_KEY) === workspaceId
  } catch (error) {
    console.warn(LOG_PREFIX, 'the tab could not record its theme check', error)
    return false
  }
}

/** Moves this tab to the server's choice: an installed one reloads once, or waits for the next page. */
function applyServerStyle(ui: UiStyleContextValue, workspaceId: string, target: UiStyle): void {
  if (!isInstalledThemeStyle(target)) {
    recordCheck(workspaceId, CHECKED)
    ui.setStyle(target)
    return
  }
  if (recordCheck(workspaceId, RELOADED)) ui.setStyle(target)
  else persistUiStyle(target)
}

/**
 * Whether the tab moved on while the check was in flight: a pick, or the tab leaving the installed
 * theme it was on when the check was sent (the host's revert, which is no pick).
 */
function movedOnSince(picksBefore: number, styleBefore: UiStyle | null, current: UiStyleContextValue): boolean {
  if (picksMade !== picksBefore) return true
  return styleBefore !== null && isInstalledThemeStyle(styleBefore) && current.style !== styleBefore
}

/** PUTs the tab's cookie-only style as the member's choice; true when the server stored it. */
async function storeTabStyle(style: UiStyle): Promise<boolean> {
  try {
    await apiClient.putThemeChoice(choiceOfStyle(style))
    return true
  } catch (error) {
    console.warn(LOG_PREFIX, "the tab's theme could not be stored as the member's choice", error)
    return false
  }
}

/**
 * Once per workspace and tab, and on each return to a workspace from another, outside safe mode: GET
 * /api/themes/active, then store the tab's own style (never one brought from another workspace) or
 * follow the server's.
 */
function useServerChoiceCheck(workspaceId: string): void {
  const ui = useUiStyleOptional()
  const uiRef = useRef(ui)
  uiRef.current = ui
  const queryClient = useContext(defaultContext)

  useEffect(() => {
    if (inSafeMode()) return
    const switched = comesFromAnother(workspaceId)
    workspaceShown = workspaceId
    if (!switched && checkedInThisTab(workspaceId)) return
    checkedInThisDocument.add(workspaceId)
    const picksBefore = picksMade
    const styleBefore = uiRef.current?.style ?? null
    const stillCurrent = (): UiStyleContextValue | null => {
      const current = uiRef.current
      if (current === null || workspaceShown !== workspaceId) return null
      return movedOnSince(picksBefore, styleBefore, current) ? null : current
    }
    const settle = async (active: unknown): Promise<void> => {
      const current = stillCurrent()
      if (current === null) return
      if (!switched && storesTabStyle(current.style, active) && (await storeTabStyle(current.style))) {
        recordCheck(workspaceId, CHECKED)
        void queryClient?.invalidateQueries({ queryKey: themeQueryKeys.active(workspaceId) })
        return
      }
      const now = stillCurrent()
      if (now === null) return
      const target = switched ? arrivalTarget(now.style, active) : reconcileTarget(now.style, active)
      if (target === null) recordCheck(workspaceId, CHECKED)
      else applyServerStyle(now, workspaceId, target)
    }
    apiClient
      .getActiveTheme()
      .then(settle)
      .catch((error: unknown) => console.warn(LOG_PREFIX, 'the theme choice could not be checked', error))
  }, [workspaceId, queryClient])
}

/**
 * Hands the workspace's installs to the style context, where the menu and ⌘K read them. They are
 * fetched only once wanted (wantInstalledThemes) and never in safe mode; until then this reads the
 * cache only, which Settings › Appearance fills.
 */
function usePublishInstalledThemes(): void {
  const setInstalledThemes = useUiStyleOptional()?.setInstalledThemes
  const wanted = useSyncExternalStore(subscribeInstallsWanted, installsWantedNow, installsWantedOnServer)
  const { data } = useInstalledThemes({ enabled: wanted && !inSafeMode() })
  useEffect(() => {
    if (setInstalledThemes) setInstalledThemes(data ?? [])
  }, [data, setInstalledThemes])
}

function ThemeChoiceSyncInWorkspace({ workspaceId }: { workspaceId: string }): null {
  usePublishInstalledThemes()
  useServerChoiceCheck(workspaceId)
  return null
}

/**
 * Mounted for the whole session by components/global-search-host.tsx, inside the workspace and query
 * providers. Renders nothing; with no query client (isolated mounts) it does nothing. Outside a workspace
 * (signed out) it lets go of this document's checks, so whoever signs in next is checked by the tab's record.
 */
export function ThemeChoiceSync() {
  const hasQueryClient = useContext(defaultContext) !== undefined
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  useEffect(() => {
    if (workspaceId === null) forgetChecksInThisDocument()
  }, [workspaceId])
  if (!hasQueryClient || workspaceId === null) return null
  return createElement(ThemeChoiceSyncInWorkspace, { workspaceId })
}

// ============= CHOOSING =============

interface StoreChoice {
  readonly next: UiStyle
  /** The style the tab had before this pick: put back when the server does not store the pick. */
  readonly previous: UiStyle
  /** This pick's number in `picksMade`: a newer pick is never undone by this one's failure. */
  readonly pick: number
  readonly workspaceId: string
  readonly setStyle: (style: UiStyle) => void
  readonly refresh: () => void
}

/** The pick has its answer: the tab waits for it no more. True when no newer pick was made. */
function settlePick(pick: number): boolean {
  if (picksMade !== pick) return false
  awaitedStyle = null
  return true
}

/** Whether the tab has moved on to another workspace, whose own check sets its style. */
function hasLeft(workspaceId: string): boolean {
  return workspaceShown !== null && workspaceShown !== workspaceId
}

/**
 * PUT the choice; Classic and Studio are already showing, an installed one reloads after, unless a
 * newer pick was made meanwhile. When the PUT fails, a pick already showing is undone (style and
 * cookie), so the tab never keeps a choice the server does not hold. A pick of a workspace the tab
 * has left is neither sent (a request goes to the workspace shown) nor applied.
 */
async function sendChoice({ next, previous, pick, workspaceId, setStyle, refresh }: StoreChoice): Promise<void> {
  const installed = isInstalledThemeStyle(next)
  if (hasLeft(workspaceId)) {
    settlePick(pick)
    return
  }
  try {
    await apiClient.putThemeChoice(choiceOfStyle(next))
  } catch (error) {
    toast.error(CHOICE_NOT_SAVED, { description: themeErrorMessage(error) })
    if (settlePick(pick) && !installed && !hasLeft(workspaceId)) setStyle(previous)
    return
  }
  const newest = settlePick(pick)
  if (hasLeft(workspaceId)) return
  recordCheck(workspaceId, CHECKED)
  refresh()
  if (newest && installed) setStyle(next)
}

/** Shows a Classic or Studio pick at once, then stores the pick after the ones before it. */
function storeChoice(choice: StoreChoice): void {
  const installed = isInstalledThemeStyle(choice.next)
  if (installed) awaitedStyle = choice.next
  else choice.setStyle(choice.next)
  choiceOutbox.queue(choice.workspaceId, () => sendChoice(choice))
}

/** The workspace's install a pick of `style` names, when its version needs this member's opt-in first; else null. */
function installNeedingOptIn(installs: readonly InstalledTheme[], style: UiStyle): InstalledTheme | null {
  if (!isInstalledThemeStyle(style)) return null
  const installId = choiceOfStyle(style)
  return installs.find((install) => install.installId === installId && needsOptIn(install)) ?? null
}

/** Hands the pick to the shared chooser, whose opt-in dialog asks first; without one (an isolated mount) nothing is stored. */
function askOptInFirst(chooser: ChooseInstall | null, install: InstalledTheme): void {
  if (chooser === null) {
    console.warn(LOG_PREFIX, 'a theme that needs an opt-in was picked with no opt-in dialog mounted; nothing was stored')
    return
  }
  chooser.chooseInstall(install)
}

/**
 * The theme menu's and ⌘K's pick: stored on the server in a workspace, then applied (above).
 * Outside a workspace (isolated mounts) it only applies the style, as before PA-12. Picking what
 * the tab shows, or waits for, does nothing; while an installed theme is being stored, picking the
 * style still showing takes that pick back. An install whose version this member has not opted in to
 * goes to the shared chooser instead (choose-install.tsx: the opt-in dialog, then the choice), never
 * straight to the server.
 */
export function useChooseStyle(): (next: UiStyle) => void {
  const ui = useUiStyleOptional()
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const queryClient = useContext(defaultContext)
  const chooser = useChooseInstallOptional()

  return useCallback(
    (next: UiStyle) => {
      if (ui === null || next === (awaitedStyle ?? ui.style)) return
      const optInFirst = installNeedingOptIn(ui.installedThemes, next)
      if (optInFirst !== null) {
        askOptInFirst(chooser, optInFirst)
        return
      }
      picksMade += 1
      awaitedStyle = null
      if (workspaceId === null) {
        ui.setStyle(next)
        return
      }
      const refresh = () => void queryClient?.invalidateQueries({ queryKey: themeQueryKeys.active(workspaceId) })
      storeChoice({ next, previous: ui.style, pick: picksMade, workspaceId, setStyle: ui.setStyle, refresh })
    },
    [ui, workspaceId, queryClient, chooser],
  )
}
