import React from 'react'
import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import path from 'path'

import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'

type LintMessage = { ruleId: string | null; message: string }
type EslintCtor = new (opts: { cwd: string; useEslintrc: boolean }) => {
  lintText: (code: string, opts: { filePath: string }) => Promise<Array<{ messages: LintMessage[] }>>
}

/**
 * Compile-time contract assertions verified by `tsc --noEmit`:
 * - `<Button size="icon">` without aria-label / aria-labelledby / srLabel must fail type-checking.
 * - `<SelectTrigger>` without aria-label / aria-labelledby / id must fail type-checking.
 */
/* eslint-disable no-restricted-syntax */
// eslint-disable-next-line @typescript-eslint/no-unused-vars
function _compileTimeContractAssertions() {
  return (
    <>
      {/* @ts-expect-error Button size="icon" requires an accessible name */}
      <Button size="icon">
        <span aria-hidden="true">×</span>
      </Button>
      <Select>
        {/* @ts-expect-error SelectTrigger requires aria-label, aria-labelledby, or id */}
        <SelectTrigger>
          <SelectValue />
        </SelectTrigger>
      </Select>
    </>
  )
}
/* eslint-enable no-restricted-syntax */

describe('Accessible name enforcement in shared UI primitives', () => {
  it('exposes accessible name on Button size="icon" via aria-label', () => {
    render(
      <Button size="icon" aria-label="Attach file">
        <svg aria-hidden="true" />
      </Button>,
    )
    expect(screen.getByRole('button', { name: 'Attach file' })).toBeInTheDocument()
  })

  it('renders sr-only text when Button size="icon" uses srLabel', () => {
    render(
      <Button size="icon" srLabel="Close modal">
        <svg aria-hidden="true" />
      </Button>,
    )
    const btn = screen.getByRole('button', { name: 'Close modal' })
    expect(btn).toBeInTheDocument()
    expect(btn.querySelector('.sr-only')?.textContent).toBe('Close modal')
  })

  it('preserves single-child Slot behavior when Button uses asChild', () => {
    render(
      <Button asChild size="icon" aria-label="Open link">
        <a href="#test">
          <svg aria-hidden="true" />
        </a>
      </Button>,
    )
    expect(screen.getByRole('link', { name: 'Open link' })).toBeInTheDocument()
  })

  it('exposes accessible name on SelectTrigger via aria-label and marks chevron aria-hidden', () => {
    render(
      <Select>
        <SelectTrigger aria-label="Sort plugins">
          <SelectValue placeholder="Popular" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="popular">Popular</SelectItem>
        </SelectContent>
      </Select>,
    )
    const trigger = screen.getByRole('combobox', { name: 'Sort plugins' })
    expect(trigger).toBeInTheDocument()
    const svg = trigger.querySelector('svg')
    expect(svg).toHaveAttribute('aria-hidden', 'true')
  })

  it('exposes accessible name on SelectTrigger paired with Label htmlFor/id', () => {
    render(
      <div>
        <Label htmlFor="team-filter-test">Filter documents by team</Label>
        <Select>
          <SelectTrigger id="team-filter-test">
            <SelectValue placeholder="All teams" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All teams</SelectItem>
          </SelectContent>
        </Select>
      </div>,
    )
    expect(screen.getByRole('combobox', { name: 'Filter documents by team' })).toBeInTheDocument()
  })
})

describe('ESLint accessible name rules (.eslintrc.json)', () => {
  const frontendDir = path.resolve(__dirname, '../../..')
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { ESLint } = require('eslint') as { ESLint: EslintCtor }
  const eslint = new ESLint({ cwd: frontendDir, useEslintrc: true })

  async function lintSnippet(code: string) {
    const [result] = await eslint.lintText(code, {
      filePath: path.join(frontendDir, 'components', '__virtual_a11y_check__.tsx'),
    })
    return result.messages.filter(
      (m: LintMessage) =>
        m.ruleId === 'jsx-a11y/control-has-associated-label' ||
        (m.ruleId === 'no-restricted-syntax' && m.message.startsWith('WCAG 4.1.2:')),
    )
  }

  it('rejects unlabeled icon-only Button (size="sm"), raw <button>, Button size="icon", and SelectTrigger', async () => {
    const badCode = `
      import React from 'react'
      export function BadControls() {
        return (
          <div>
            <Button size="sm"><Paperclip /></Button>
            <button type="button"><X /></button>
            <Button size="icon"><Menu /></Button>
            <SelectTrigger><SelectValue /></SelectTrigger>
          </div>
        )
      }
    `
    const msgs = await lintSnippet(badCode)
    expect(msgs.length).toBeGreaterThanOrEqual(4)
  })

  it('accepts properly labeled icon buttons, text buttons, and SelectTrigger controls', async () => {
    const goodCode = `
      import React from 'react'
      export function GoodControls() {
        return (
          <div>
            <Button size="sm" aria-label="Attach file"><Paperclip aria-hidden="true" /></Button>
            <button type="button" aria-label="Close"><X aria-hidden="true" /></button>
            <Button size="icon" srLabel="Open menu"><Menu aria-hidden="true" /></Button>
            <Button size="sm"><Plus aria-hidden="true" /> Add item</Button>
            <SelectTrigger aria-label="Sort plugins"><SelectValue /></SelectTrigger>
            <SelectTrigger id="team-select"><SelectValue /></SelectTrigger>
          </div>
        )
      }
    `
    const msgs = await lintSnippet(goodCode)
    expect(msgs).toEqual([])
  })
})
