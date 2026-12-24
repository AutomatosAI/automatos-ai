import { describe, expect, it } from 'vitest'

import { csvOf } from '../csv'

describe('query results as CSV', () => {
  it('writes 0 and false, and leaves only a missing value empty', () => {
    expect(csvOf([{ n: 0, paid: false, note: null, more: undefined }])).toBe('n,paid,note,more\n0,false,,')
  })

  it('quotes a comma, a line break and a quote, in a header too', () => {
    expect(csvOf([{ 'a,b': 'x,y', note: 'two\nlines', said: 'say "hi"' }]))
      .toBe('"a,b",note,said\n"x,y","two\nlines","say ""hi"""')
  })

  it('writes a JSON column as JSON', () => {
    expect(csvOf([{ meta: { a: 1 } }])).toBe('meta\n"{""a"":1}"')
  })

  it('is empty without rows', () => {
    expect(csvOf([])).toBe('')
  })
})
