import { describe, expect, it } from 'vitest'

import { errorText } from '@/lib/error-text'

const FAILED = 'Could not load the environments.'
const refused = (status: number, detail: unknown, message = `HTTP ${status}`) =>
  Object.assign(new Error(message), { status, body: { detail } })

describe('errorText', () => {
  it.each([
    ['a sentence', refused(409, 'Someone else is already checking this pull request.')],
    ['a structured detail', refused(409, { message: 'Someone else is already checking this pull request.' })],
  ])("shows the server's own words when they are %s", (_name, err) => {
    expect(errorText(err, FAILED)).toEqual({ message: 'Someone else is already checking this pull request.' })
  })

  it.each([
    [refused(500, 'pdlc_app_environments violates check constraint'), 'Try again.'],
    [refused(422, '[{"loc": ["body", "repo"], "msg": "field required"}]'), 'Check what you entered'],
    [refused(403, undefined, 'Forbidden'), 'Ask a workspace admin'],
    [refused(404, undefined, 'Not Found'), 'It may have been removed'],
    [refused(500, 'Traceback (most recent call last): boom'), 'Try again.'],
    [new TypeError("Cannot read properties of undefined (reading 'items')"), 'Try again.'],
  ])('puts anything else under details, behind what failed and what to do: %s', (err, next) => {
    const { message, details } = errorText(err, FAILED)
    expect(message.startsWith(`${FAILED} `)).toBe(true)
    expect(message).toContain(next)
    expect(message).not.toContain(details)
    expect(details).toBeTruthy()
  })

  it('says when the server cannot be reached, and says something for nothing at all', () => {
    expect(errorText(new TypeError('Failed to fetch'), FAILED).message).toContain("Automatos can't be reached")
    expect(errorText(undefined, FAILED)).toEqual({ message: `${FAILED} Try again.` })
  })
})
