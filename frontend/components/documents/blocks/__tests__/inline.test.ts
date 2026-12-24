/** The editing string shows neither bold text nor fallbacks: an edit keeps both. */
import { describe, expect, it } from 'vitest'

import { insertToken, parseInline, serializeInline } from '../inline'
import type { Inline } from '../types'

const SUBJECT: Inline[] = [
  { type: 'text', text: 'Re: ', marks: ['bold'] },
  { type: 'variable', path: 'data.subject', fallback: '' },
]

describe('parseInline', () => {
  it('reads text and variables from a string with nothing before it', () => {
    expect(parseInline('Dear {{user.name}},')).toEqual([
      { type: 'text', text: 'Dear ' },
      { type: 'variable', path: 'user.name' },
      { type: 'text', text: ',' },
    ])
    expect(parseInline('')).toEqual([])
  })

  it('returns the same content when nothing was edited', () => {
    expect(parseInline(serializeInline(SUBJECT), SUBJECT)).toEqual(SUBJECT)
  })

  it('keeps bold and the fallback when text is added at the end', () => {
    expect(parseInline('Re: {{data.subject}} today', SUBJECT)).toEqual([...SUBJECT, { type: 'text', text: ' today' }])
  })

  it('keeps bold on a bold run that is itself edited', () => {
    expect(parseInline('About: {{data.subject}}', SUBJECT)).toEqual([{ type: 'text', text: 'About: ', marks: ['bold'] }, SUBJECT[1]])
  })

  it('leaves the text beside a bold run plain', () => {
    const due: Inline[] = [
      { type: 'text', text: 'Due: ', marks: ['bold'] },
      { type: 'text', text: 'on receipt' },
    ]
    expect(parseInline('Due: on delivery', due)).toEqual([due[0], { type: 'text', text: 'on delivery' }])
  })

  it('keeps both when a variable is inserted before another one', () => {
    const text = insertToken(serializeInline(SUBJECT), 4, 'data.client')
    expect(parseInline(text, SUBJECT)).toEqual([SUBJECT[0], { type: 'variable', path: 'data.client' }, SUBJECT[1]])
  })

  describe('with the same variable twice', () => {
    const TWICE: Inline[] = [
      { type: 'text', text: 'Net ' },
      { type: 'variable', path: 'data.total', fallback: 'net' },
      { type: 'text', text: ' or ' },
      { type: 'variable', path: 'data.total', fallback: 'gross' },
    ]
    const [NET, , GROSS] = TWICE.slice(1)

    it('leaves the second its own fallback when the first is deleted', () => {
      expect(parseInline('Net  or {{data.total}}', TWICE, 4)).toEqual([{ type: 'text', text: 'Net  or ' }, GROSS])
      expect(parseInline('Net {{data.total}}', TWICE, 4)).toEqual([TWICE[0], GROSS])
    })

    it('leaves the first its own when the second is deleted', () => {
      expect(parseInline('Net {{data.total}} or ', TWICE)).toEqual([TWICE[0], NET, { type: 'text', text: ' or ' }])
    })

    it('gives a variable inserted before them no fallback of theirs', () => {
      const added = { type: 'variable', path: 'data.total' }
      const token = '{{data.total}}'
      const text = serializeInline(TWICE)
      expect(parseInline(insertToken(text, 0, 'data.total'), TWICE, token.length)).toEqual([added, ...TWICE])
      expect(parseInline(insertToken(text, 4, 'data.total'), TWICE, 4 + token.length)).toEqual([TWICE[0], added, ...TWICE.slice(1)])
    })
  })

  it('does not change the content it was given', () => {
    const before = JSON.stringify(SUBJECT)
    parseInline('New {{data.subject}}', SUBJECT)
    expect(JSON.stringify(SUBJECT)).toBe(before)
  })
})
