/**
 * PRD-288 §9.4 — the menu core serves (`GET /api/menu`), as the browser reads it.
 *
 * One document for Studio's sidebar, the classic rail, the classic phone menu and every theme
 * (through `useCoreNav()`): core's own sections first, then one section for each module the
 * caller may see. Core has already applied the edition, role and plan rules; the browser draws
 * what it is given and nothing else.
 */

export const MENU_SCHEMA = 'automatos-menu/v1'

/**
 * PRD-291 §4.10 — one sub-entry of an entry, one level only. Its id is `<entry id>/<slug>`; it is
 * active on its `match` prefixes, read by the entry's own rule (lib/menu/active.ts).
 */
export interface MenuChild {
  readonly id: string
  readonly label: string
  /** A path inside the app. */
  readonly href: string
  /** The paths this sub-entry is active on. */
  readonly match: readonly string[]
}

export interface MenuEntry {
  readonly id: string
  readonly label: string
  /** The classic phone menu's label. */
  readonly short_label: string
  readonly description: string | null
  /** A path inside the app, or an https URL when `external`. */
  readonly href: string
  /** A name the browser maps to its own icon (lib/menu/icons.ts); an unknown name draws a default. */
  readonly icon: string
  /** The name an admin's icon setting uses for a core entry (useSystemIcons); null for none. */
  readonly icon_key: string | null
  /** Opens in a new tab (Docs). */
  readonly external: boolean
  /** The paths this entry is active on (lib/menu/active.ts). */
  readonly match: readonly string[]
  /** PRD-291 §4.10 — the entry's sub-entries, in order; absent when it has none (never empty). */
  readonly children?: readonly MenuChild[]
}

/** The module a section belongs to; null for core's own sections. */
export interface MenuModule {
  readonly id: string
  readonly name: string
  readonly version: string
  readonly read_only: boolean
}

export interface MenuSection {
  readonly id: string
  /** The group heading ('OPERATIONS', or a module's own). */
  readonly label: string
  readonly module: MenuModule | null
  readonly entries: readonly MenuEntry[]
}

export interface MenuDocument {
  readonly schema: typeof MENU_SCHEMA
  readonly sections: readonly MenuSection[]
  /** Docs and Settings, at the foot of Studio's sidebar. */
  readonly footer: readonly MenuEntry[]
}
