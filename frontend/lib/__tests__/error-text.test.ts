import { describe, expect, it } from 'vitest'

import { errorText, reloadErrorText } from '@/lib/error-text'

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
    [refused(409, 'INSERT INTO pdlc_apps VALUES'), 'Refresh the page'],
    [refused(500, 'Traceback (most recent call last): boom'), 'Try again.'],
    [new TypeError("Cannot read properties of undefined (reading 'items')"), 'Try again.'],
  ])('puts anything else under details, behind what failed and what to do: %s', (err, next) => {
    const { message, details } = errorText(err, FAILED)
    expect(message.startsWith(`${FAILED} `)).toBe(true)
    expect(message).toContain(next)
    expect(message).not.toContain(details)
    expect(details).toBeTruthy()
  })

  it.each([
    'Invalid GitHub pull request URL. Expected https://github.com/<owner>/<repo>/pull/<number>.',
    'order_id has to be a number.',
  ])('keeps a refusal that says what to do, code names and all: %s', (said) => {
    expect(errorText(refused(422, said), FAILED)).toEqual({ message: said })
    expect(errorText(refused(500, said), FAILED).message.startsWith(FAILED)).toBe(true)
  })

  it('keeps a refusal in everyday words whatever its status', () => {
    const said = "App 'X' has no command that runs its tests. Add one on the app's own page under Apps first."
    expect(errorText(refused(422, said), FAILED)).toEqual({ message: said })
    expect(errorText(refused(500, said), FAILED).message).toBe(said)
  })

  it('takes everyday words for what they are, not for database code', () => {
    expect(errorText(new Error('Select an app from the list first.'), FAILED).message).toBe('Select an app from the list first.')
  })

  it('does not show the name of a missing permission', () => {
    expect(errorText(refused(403, 'Permission denied: workspace:manage'), FAILED).message).toBe(
      `${FAILED} You may not have permission. Ask a workspace admin.`,
    )
  })

  it('does not blame the connection when the server answered', () => {
    expect(errorText(refused(500, 'Upload failed'), FAILED).message).not.toContain("can't be reached")
    expect(errorText(refused(500, 'Failed to fetch activity feed'), FAILED).message).toBe('Failed to fetch activity feed')
  })

  it("keeps the api client's words for a session that ended", () => {
    const ended = refused(401, 'token_expired', 'Your session has expired. Sign in again to continue.')
    expect(errorText(ended, FAILED).message).toBe('Your session has expired. Sign in again to continue.')
  })

  it('says when the server cannot be reached, and says something for nothing at all', () => {
    expect(errorText(new TypeError('Failed to fetch'), FAILED).message).toContain("Automatos can't be reached")
    expect(errorText(undefined, FAILED)).toEqual({ message: `${FAILED} Try again.` })
  })
  it('always says first that a page could not reload, also before the server’s own words', () => {
    expect(reloadErrorText(refused(503, 'Service Unavailable')).message).toMatch(/^Could not reload\. Try again\./)
    expect(reloadErrorText(refused(403, 'Ask an owner to let you in.')).message).toBe('Could not reload. Ask an owner to let you in.')
  })
})
