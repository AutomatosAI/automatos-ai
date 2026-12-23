'use client'

/**
 * PRD-293 §4.2, D17 — one audit place: the workspace's audit log is in Command Center › Governance, and the
 * Credentials section links there rather than drawing a log of its own.
 */
import Link from 'next/link'

import { sectionHref } from '@/lib/command-center/sections'

import { CREDENTIALS_AUDIT_LINE, OPEN_AUDIT_LOG } from './settings-copy'

export function AuditLogLink() {
  return (
    <p className="text-sm text-muted-foreground" data-testid="settings-audit-log-link">
      {CREDENTIALS_AUDIT_LINE}{' '}
      <Link href={sectionHref('governance')} className="font-medium text-primary underline-offset-4 hover:underline">
        {OPEN_AUDIT_LOG}
      </Link>
    </p>
  )
}
