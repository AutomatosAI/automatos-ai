/**
 * PRD-301 §4.3, §4.7 — comparing Studio looks, as the editor needs it: whether two looks are the same, which
 * groups differ, and what a person's layer holds (only what differs from the look under it, D14).
 *
 * Colours compare by their ten colours, never by the derived tokens: the tokens follow from the colours, and a
 * look read from the server and the same look derived in the browser must compare equal. Pure, no React.
 */
import type {
  StudioColours,
  StudioFonts,
  StudioLocks,
  StudioLook,
  StudioLookFields,
  StudioShape,
} from './contract'
import { STUDIO_COLOUR_FIELDS, STUDIO_TONES } from './contract'

/** The groups of a look, in the editor's order; density and motion are one card (D8). */
export const LOOK_GROUPS = ['colours', 'fonts', 'shape', 'density'] as const
export type LookGroup = (typeof LOOK_GROUPS)[number]

type Colours = Pick<StudioColours, 'light' | 'dark'> | null

/** Both Studio's own (null), or the same ten colours. */
export function sameColours(a: Colours, b: Colours): boolean {
  if (a === null || b === null) return a === b
  return STUDIO_TONES.every((tone) =>
    STUDIO_COLOUR_FIELDS.every((field) => a[tone][field].toLowerCase() === b[tone][field].toLowerCase()))
}

/** The same value under every key of `a` and `b`. */
export function sameRecord<T extends object>(a: T, b: T): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)])
  return [...keys].every((key) => (a as Record<string, unknown>)[key] === (b as Record<string, unknown>)[key])
}

/** Whether `group` holds the same values in both looks. */
export function sameGroup(group: LookGroup, a: StudioLook, b: StudioLook): boolean {
  if (group === 'colours') return sameColours(a.colours, b.colours)
  if (group === 'fonts') return sameRecord(a.fonts, b.fonts)
  if (group === 'shape') return sameRecord(a.shape, b.shape)
  return a.density === b.density && a.motion === b.motion
}

/** Every group the same; the preset a look started from is not compared. */
export function sameLook(a: StudioLook, b: StudioLook): boolean {
  return LOOK_GROUPS.every((group) => sameGroup(group, a, b))
}

export function sameLocks(a: StudioLocks, b: StudioLocks): boolean {
  return sameRecord(a, b)
}

/** The groups whose values differ, in the editor's order. */
export function differingGroups(a: StudioLook, b: StudioLook): readonly LookGroup[] {
  return LOOK_GROUPS.filter((group) => !sameGroup(group, a, b))
}

/** Only the keys of `next` whose value differs from `base`'s. */
export function diffRecord<T extends object>(next: T, base: T): Partial<T> {
  const changed = Object.entries(next).filter(([key, value]) => (base as Record<string, unknown>)[key] !== value)
  return Object.fromEntries(changed) as Partial<T>
}

function nonEmpty<T extends object>(value: T | undefined): value is T {
  return value !== undefined && Object.keys(value).length > 0
}

/** A locked group keeps the person's own fields as they were (D15); an open one holds what differs now. */
function fieldGroup<T extends object>(locked: boolean, kept: Partial<T> | undefined, next: T, base: T): Partial<T> | undefined {
  if (locked) return kept
  const changed = diffRecord(next, base)
  return nonEmpty(changed) ? changed : undefined
}

/**
 * The person's fields to save (D14): only what differs from the look under theirs (the workspace look, else the
 * *Studio* preset). Colours are one group: all ten with their tokens, or `null` for Studio's own over a workspace
 * that set colours. A locked group's fields are kept as they were, never deleted (D15).
 */
export function personalFields(
  look: StudioLook, base: StudioLook, previous: StudioLookFields, locks: StudioLocks,
): StudioLookFields {
  const fonts = fieldGroup<StudioFonts>(locks.fonts, previous.fonts, look.fonts, base.fonts)
  const shape = fieldGroup<StudioShape>(locks.shape, previous.shape, look.shape, base.shape)
  const colours = locks.colours ? previous.colours : sameColours(look.colours, base.colours) ? undefined : look.colours
  return {
    ...(colours === undefined ? {} : { colours }),
    ...(nonEmpty(fonts) ? { fonts } : {}),
    ...(nonEmpty(shape) ? { shape } : {}),
    ...(look.density === base.density ? {} : { density: look.density }),
    ...(look.motion === base.motion ? {} : { motion: look.motion }),
  }
}

/** The person's layer on top of `base`: an open group takes their fields, a locked one stays the workspace's. */
export function withFields(base: StudioLook, fields: StudioLookFields, locks: StudioLocks): StudioLook {
  const colours = !locks.colours && fields.colours !== undefined ? fields.colours : base.colours
  return {
    ...base,
    colours,
    fonts: locks.fonts ? base.fonts : { ...base.fonts, ...fields.fonts },
    shape: locks.shape ? base.shape : { ...base.shape, ...fields.shape },
    density: fields.density ?? base.density,
    motion: fields.motion ?? base.motion,
  }
}
