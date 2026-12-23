/**
 * PRD-293 §4.2, D17 — the Credentials section draws no audit log of its own; it links to the workspace's one audit
 * log, in Command Center › Governance, at the address the Command Center gives that section.
 */
import type { ReactNode } from 'react'
import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode }) => <a href={href} {...rest}>{children}</a>,
}))

import { sectionHref } from '@/lib/command-center/sections'

import { AuditLogLink } from '../audit-log-link'

describe('the audit log link (D17)', () => {
  it('opens Command Center › Governance', () => {
    render(<AuditLogLink />)

    const link = screen.getByRole('link', { name: 'Open the audit log' })
    expect(link).toHaveAttribute('href', sectionHref('governance'))
    expect(link).toHaveAttribute('href', '/command-center/governance')
    expect(screen.getByTestId('settings-audit-log-link')).toHaveTextContent('Command Center › Governance')
  })
})
