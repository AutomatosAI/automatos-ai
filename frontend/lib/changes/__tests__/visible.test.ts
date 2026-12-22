/** PRD-316 §4.3 — nothing in a change can be on the page and not be seen. */
import { expect, it } from 'vitest'

import { visible } from '../visible'

it.each([
  ['a zero-width space', 'a\u200Bb', 'a\\u{200B}b'],
  ['text turned back to front', 'x\u202Eabc\u202C', 'x\\u{202E}abc\\u{202C}'],
  ['a carriage return', 'a\rb', 'a\\u{D}b'],
  ['a space that is not a space', 'a\u00A0b', 'a\\u{A0}b'],
  ['a tag character', 'a\u{E0041}', 'a\\u{E0041}'],
  ['a filler and a variation selector', '\u3164\uFE0F', '\\u{3164}\\u{FE0F}'],
])('writes out %s', (_name, text, shown) => {
  expect(visible(text)).toBe(shown)
})

it('leaves ordinary text alone, line ends, tabs, accents and other scripts included', () => {
  const text = 'replicas: 12\n\tcafé — 東京 🚀 שלום'
  expect(visible(text)).toBe(text)
})
