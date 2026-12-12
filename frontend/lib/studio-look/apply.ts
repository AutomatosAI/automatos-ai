import { STUDIO_LOOK_ATTRIBUTE_NAMES } from './values'

/**
 * PRD-301 §4.4 (US-204) — a Studio look on <html> in the browser: its properties with
 * style.setProperty and its attributes with setAttribute, never anything built into a script.
 *
 * The painter keeps what it set (PaintedStudioLook) and takes off exactly that: a property it set for the
 * last look but not for this one comes off, and leaving Studio or a look of null takes off everything it
 * set. Inline properties nobody else sets under Studio (the theme look runtime is off there). The two
 * attributes are the look's alone, and the root layout may have rendered them for the first paint, so
 * any of the two the look doesn't set comes off, whoever put it there.
 */

export interface PaintedStudioLook {
  readonly vars: readonly string[]
}

export const NOTHING_PAINTED: PaintedStudioLook = { vars: [] }

/** The id of the root layout's first-paint <style> element. */
export const STUDIO_LOOK_STYLE_ID = 'automatos-studio-look'

function setAttributes(root: HTMLElement, attributes: Readonly<Record<string, string>>): void {
  STUDIO_LOOK_ATTRIBUTE_NAMES.filter((name) => !Object.prototype.hasOwnProperty.call(attributes, name)).forEach((name) =>
    root.removeAttribute(name),
  )
  Object.entries(attributes).forEach(([name, value]) => root.setAttribute(name, value))
}

/** Paints `vars` and `attributes` (already checked: paint.ts) on `root`; what `previous` set and these don't comes off. */
export function applyStudioLook(
  root: HTMLElement,
  vars: Readonly<Record<string, string>>,
  attributes: Readonly<Record<string, string>>,
  previous: PaintedStudioLook,
): PaintedStudioLook {
  previous.vars.filter((name) => !Object.prototype.hasOwnProperty.call(vars, name)).forEach((name) => root.style.removeProperty(name))
  Object.entries(vars).forEach(([name, value]) => root.style.setProperty(name, value))
  setAttributes(root, attributes)
  return { vars: Object.keys(vars) }
}

/** Takes off every property `previous` set and both look attributes; other inline styles and attributes stay. */
export function clearStudioLook(root: HTMLElement, previous: PaintedStudioLook): PaintedStudioLook {
  previous.vars.forEach((name) => root.style.removeProperty(name))
  setAttributes(root, {})
  return NOTHING_PAINTED
}

/**
 * Switches off the root layout's first-paint <style> once the browser has its own answer: from then on the
 * painter owns the look, and a look taken away (reset to plain Studio) must not stay painted by the first
 * paint's rules. The element stays in the DOM (React rendered it); only its sheet is disabled.
 */
export function retireFirstPaintStyle(doc: Document): void {
  const element = doc.getElementById(STUDIO_LOOK_STYLE_ID)
  if (element instanceof HTMLStyleElement && element.sheet !== null) element.sheet.disabled = true
}
