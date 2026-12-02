/**
 * The style classes the root layout's boot put on <html>, read back in the browser.
 *
 * The boot script (boot.ts, THEME_BOOT_SCRIPT) runs once, as the page is parsed, and puts the
 * style's classes on <html> (`studio`, and an installed theme's own). React never owns them:
 * <html className> carries the font variables alone. So when React cannot attach to the page the
 * server sent and rebuilds it in the browser, it resets <html> to the attributes it renders
 * itself, and the style's classes go with the rest. Every Studio rule hangs off `.studio`, so the
 * page then draws with no styles. `restoreBootClasses` puts them back.
 */
import { THEME_BOOT_ELEMENT_ID } from './boot'
import { HTML_CLASS_PATTERN } from './constants'
import { isSafeModeHere } from './safe-mode'

/** The classes the root layout's boot put on <html>, read from its JSON element; none if unreadable. */
export function bootAddedClasses(): string[] {
  try {
    const boot: unknown = JSON.parse(document.getElementById(THEME_BOOT_ELEMENT_ID)?.textContent || 'null')
    const added = boot !== null && typeof boot === 'object' ? (boot as { addClasses?: unknown }).addClasses : null
    return Array.isArray(added) ? added.filter((name): name is string => typeof name === 'string') : []
  } catch {
    return []
  }
}

/**
 * Puts back each class the boot added that <html> no longer has. It adds only what the boot script
 * itself would (the same class pattern) and removes nothing. In safe mode it does nothing: safe
 * mode took the theme's first paint off on purpose.
 */
export function restoreBootClasses(): void {
  if (isSafeModeHere()) return
  const root = document.documentElement
  bootAddedClasses()
    .filter((name) => HTML_CLASS_PATTERN.test(name) && !root.classList.contains(name))
    .forEach((name) => root.classList.add(name))
}
