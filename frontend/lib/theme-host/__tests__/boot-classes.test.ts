/**
 * The style classes come back when the page was rebuilt in the browser (boot-classes.ts).
 *
 * The boot script puts `studio` on <html> once, as the page is parsed. When React rebuilds the
 * page in the browser it resets <html> to the font variables alone, and Studio draws with no
 * styles. `restoreBootClasses` reads what the boot added and puts back what is missing: nothing
 * else, nothing the boot script would refuse, and nothing in safe mode.
 */
import { afterEach, describe, expect, it } from 'vitest'

import { THEME_BOOT_ELEMENT_ID } from '../boot'
import { bootAddedClasses, restoreBootClasses } from '../boot-classes'

const FONT_CLASSES = '__variable_6fa4e4 __variable_ec48ec'
const root = document.documentElement

function bootElement(text: string): void {
  const boot = document.createElement('script')
  boot.type = 'application/json'
  boot.id = THEME_BOOT_ELEMENT_ID
  boot.textContent = text
  document.head.appendChild(boot)
}

function bootAdding(addClasses: unknown): void {
  bootElement(JSON.stringify({ addClasses, removeClasses: [] }))
}

afterEach(() => {
  document.getElementById(THEME_BOOT_ELEMENT_ID)?.remove()
  root.className = ''
  window.sessionStorage.clear()
  window.history.replaceState(null, '', '/')
})

describe('restoreBootClasses', () => {
  it('puts back a class the boot added once <html> has been reset to the font variables', () => {
    bootAdding(['studio', 'theme-play'])
    root.className = FONT_CLASSES

    restoreBootClasses()

    expect(root.classList.contains('studio')).toBe(true)
    expect(root.classList.contains('theme-play')).toBe(true)
    FONT_CLASSES.split(' ').forEach((name) => expect(root.classList.contains(name)).toBe(true))
  })

  it('changes nothing on a page that still has its classes, and keeps every other class', () => {
    bootAdding(['studio'])
    root.className = `${FONT_CLASSES} studio dark`

    restoreBootClasses()

    expect(root.className).toBe(`${FONT_CLASSES} studio dark`)
  })

  it('adds nothing the boot script would refuse', () => {
    bootAdding(['Studio', 'x', 'has space', 'a'.repeat(40), 7, null, 'studio'])
    root.className = FONT_CLASSES

    restoreBootClasses()

    expect(root.className).toBe(`${FONT_CLASSES} studio`)
  })

  it('adds nothing when the boot added nothing (Classic)', () => {
    bootAdding([])
    root.className = FONT_CLASSES

    restoreBootClasses()

    expect(root.className).toBe(FONT_CLASSES)
  })

  it('does nothing in safe mode, which took the first paint off on purpose', () => {
    bootAdding(['studio', 'theme-play'])
    root.className = `${FONT_CLASSES} studio`
    window.history.replaceState(null, '', '/agents?safe_mode=themes')

    restoreBootClasses()

    expect(root.classList.contains('theme-play')).toBe(false)
  })

  it.each([
    ['no boot element', null],
    ['a boot that is not JSON', '{not json'],
    ['a boot that is not an object', '"studio"'],
    ['a boot whose classes are not a list', '{"addClasses":"studio"}'],
  ])('reads nothing from %s and does not throw', (_name, text) => {
    if (text !== null) bootElement(text)
    root.className = FONT_CLASSES

    expect(bootAddedClasses()).toEqual([])
    expect(() => restoreBootClasses()).not.toThrow()
    expect(root.className).toBe(FONT_CLASSES)
  })
})
