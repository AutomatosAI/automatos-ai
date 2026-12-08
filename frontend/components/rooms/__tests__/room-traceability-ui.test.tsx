import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import React from 'react'

import { toMessageViews, type ShownMessage } from '@/lib/rooms/message-view'
import { RoomMessageItem } from '../room-message'
import { ReportViewer } from '@/components/activity/report-viewer'

vi.mock('@/hooks/use-reports-api', () => ({
  useReport: () => ({
    isLoading: false,
    data: {
      report: {
        id: 'rep-1',
        title: 'TASK-101 Fix Report',
        report_type: 'delivery',
        status: 'ok',
        agent_name: 'Sandbox Coding Engineer',
        created_at: '2026-12-07T20:00:00Z',
        content: '## Root Cause\n\nRemoved **extra cent** subtraction in `discount.py`.',
        metrics: null,
        attachments: [],
        grade: null,
        grade_notes: null,
      },
    },
  }),
  useGradeReport: () => ({ mutate: vi.fn(), isLoading: false }),
}))

vi.mock('@/components/activity/report-viewer-parts', () => ({
  ReportViewerHeader: () => <div data-testid="report-header" />,
  ReportMetrics: () => null,
  ReportAttachments: () => null,
}))

vi.mock('@/components/activity/report-grade-form', () => ({
  ReportGradeForm: () => null,
}))

afterEach(cleanup)

describe('PRD-296 W4 — Room thinking/receipts & Agent Report Markdown UI', () => {
  it('renders collapsible Thought process, Working notes, and Receipts on saved room messages', () => {
    const saved: ShownMessage = {
      id: 'm-agent-1',
      role: 'assistant',
      author: { type: 'agent', id: 31, name: 'Sandbox Coding Engineer' },
      mentions: [],
      replyTo: null,
      createdAt: '2026-12-07T22:00:00Z',
      parts: [
        { type: 'reasoning', reasoning: 'Inspected discount.py and saw - 1 cent bug.' },
        { type: 'narration', narration: 'Cloning repo\n\nRunning pytest' },
        {
          type: 'receipts',
          receipts: [
            {
              action: 'sandbox_exec',
              kind: 'read',
              subject: 'pytest',
              effect: '3 passed',
              status: 'done',
              reason: null,
              link: null,
            },
          ],
        },
        { type: 'text', text: 'All tests pass now.' },
      ],
    }

    const [view] = toMessageViews([saved], 1)
    render(<ol><RoomMessageItem view={view} /></ol>)

    const reasoning = screen.getByTestId('reasoning-block')
    expect(reasoning).toBeInTheDocument()
    expect(reasoning).not.toHaveAttribute('open')
    expect(screen.getByText('Thought process')).toBeInTheDocument()
    expect(screen.getByTestId('room-working-notes')).toHaveTextContent('Working notes (2)')
    expect(screen.getByTestId('receipts-block')).toHaveTextContent('pytest: 3 passed')
    expect(screen.getByText('All tests pass now.')).toBeInTheDocument()
  })

  it('renders agent report content as formatted Markdown instead of raw markdown characters', () => {
    render(<ReportViewer reportId="rep-1" onClose={vi.fn()} />)
    expect(screen.getByRole('heading', { name: 'Root Cause', level: 2 })).toBeInTheDocument()
    expect(screen.getByText('extra cent').tagName).toBe('STRONG')
    expect(screen.getByText('discount.py').tagName).toBe('CODE')
  })
})
