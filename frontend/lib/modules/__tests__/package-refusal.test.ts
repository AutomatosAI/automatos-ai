/**
 * PRD-288 D24 — a refused package, as one sentence: the package check's own sentence as it is; a request-check 422
 * (a list as `detail`) as its items' messages joined, or a fixed sentence, never the raw list.
 */
import { describe, expect, it } from 'vitest'

import { PACKAGE_REQUEST_REFUSED } from '../labels'
import { packageRefusalMessage } from '../package-refusal'

function refused(status: number, detail: unknown): Error {
  return Object.assign(new Error(JSON.stringify(detail)), { status, body: { detail } })
}

describe('packageRefusalMessage', () => {
  it("shows the package check's sentence as it is", () => {
    const sentence = 'The manifest names the module acme.other; add it at /api/modules/acme.other/package.'
    expect(packageRefusalMessage(refused(422, sentence))).toBe(sentence)
    expect(packageRefusalMessage(refused(409, sentence))).toBe(sentence)
  })

  it("joins a list detail's messages into one line", () => {
    const detail = [
      { loc: ['body', 'manifest'], msg: 'Input should be a valid dictionary', type: 'dict_type' },
      { loc: ['body', 'files', 'a'], msg: 'Input should be a valid string', type: 'string_type' },
    ]
    expect(packageRefusalMessage(refused(422, detail))).toBe(
      'Input should be a valid dictionary; Input should be a valid string',
    )
  })

  it('shows a fixed sentence for a list with no message, never the raw list', () => {
    expect(packageRefusalMessage(refused(422, [{ loc: ['body'] }, 'x']))).toBe(PACKAGE_REQUEST_REFUSED)
    expect(packageRefusalMessage(refused(422, []))).toBe(PACKAGE_REQUEST_REFUSED)
  })
})
