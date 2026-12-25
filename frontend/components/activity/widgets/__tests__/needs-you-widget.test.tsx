/**
 * PRD-244 review batch 2 — "Needs you": everything only a human can move, in one place.
 * PRD-252 R1: each row opens the item itself. R5: one endpoint serves the number and
 * the rows; the header's number is the rows listed. F246: stuck tickets are a family,
 * each saying why, and a mission's plan carries its card's number. F274: an approval
 * is named by its ticket's number and title, and the steps an ended mission left open
 * are one row that names each step and opens the mission.
 */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, cleanup, within } from '@testing-library/react'

const query = vi.hoisted(() => ({ data: undefined as any, isLoading: false, isError: false }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => query }))

import { NeedsYouWidget } from '@/components/activity/widgets/needs-you-widget'
import type { NeedsYou } from '@/hooks/use-needs-you'

type Rows = NeedsYou['rows']
const EMPTY: Rows = { review: [], question: [], approval: [], stuck: [], failed: [] }

function waiting(rows: Partial<Rows>, counts?: Partial<NeedsYou['counts']>): NeedsYou {
  const all: Rows = { ...EMPTY, ...rows }
  const c = {
    review: all.review.length, question: all.question.length, approval: all.approval.length,
    stuck: all.stuck.length, failed: all.failed.length, ...counts,
  }
  return { total: c.review + c.question + c.approval + c.stuck + c.failed, counts: c, rows: all }
}

beforeEach(() => {
  query.data = undefined
  query.isLoading = false
  query.isError = false
})
afterEach(cleanup)

describe('NeedsYouWidget', () => {
  it('with nothing waiting, says so and fabricates no count', () => {
    query.data = waiting({})
    render(<NeedsYouWidget />)
    expect(screen.getByText('Nothing on your plate. Grab a tea.')).toBeInTheDocument()
    expect(screen.queryByText(/waiting$/)).toBeNull()
  })

  it('lists every row it counts, so the number is the rows below it', () => {
    query.data = waiting({
      review: [{ ticket_id: 760, title: 'Monday dispatch', agent_name: 'CLUB SECRETARY', mission_id: null, at: null }],
      question: [{ source: 'grant', id: '41', title: '## Which café?', ticket_id: 612, agent_name: 'Rota', at: null }],
      approval: [
        { source: 'grant', id: '11', title: 'Send the price list', ticket_id: 760, agent_name: null, at: null },
        { source: 'mission', id: 'm1', title: 'Ship the invoice run', ticket_id: null, agent_name: null, at: null },
      ],
      failed: [{ ticket_id: 770, title: 'Weekly numbers', agent_name: null, mission_id: null, at: null }],
    })
    render(<NeedsYouWidget />)
    expect(screen.getByText('5 waiting')).toBeInTheDocument()
    expect(screen.getAllByRole('link').filter((a) => !/→$/.test(a.textContent ?? ''))).toHaveLength(5)
    for (const family of ['In review · 1', 'Questions · 1', 'Approvals · 2', 'Failed · 1']) {
      expect(screen.getByText(family)).toBeInTheDocument()
    }
  })

  it('opens what a workflow asks, waits for or failed at in its run (PRD-320)', () => {
    const run = { ticket_id: 9, number: '#0009', agent_name: null, mission_id: 'm1', opens: 'mission' as const, at: null, run_id: 'run-1' }
    query.data = waiting({
      approval: [{ ...run, source: 'workflow', id: '7', title: 'Approve the change: acme/shop#12' }, { ...run, source: 'workflow', id: '8', title: 'Agree to it: acme/shop#12' }],
      stuck: [{ ...run, title: 'Merge it: acme/shop#12', why: 'workflow_stuck' }],
      failed: [{ ...run, title: 'Workflow: Take a change live' }],
    })
    render(<NeedsYouWidget />)
    const rows = screen.getAllByRole('link', { name: /#0009/ })
    expect(rows.map((row) => row.getAttribute('href'))).toEqual(Array(4).fill('/assignments?tab=workflows&run=run-1'))
    expect(rows[2].textContent).toContain('Nobody here can end this wait as things are')
    expect(screen.queryByRole('button', { name: /Try again/ })).toBeNull()
  })

  it('opens each row at the thing itself', () => {
    query.data = waiting({
      review: [{ ticket_id: 760, title: 'Monday dispatch', agent_name: null, mission_id: null, at: null }],
      question: [
        { source: 'grant', id: '41', title: 'Which café?', ticket_id: 612, agent_name: null, at: null },
        { source: 'grant', id: '42', title: 'Which vendor?', ticket_id: null, agent_name: null, at: null },
      ],
      approval: [
        { source: 'grant', id: '11', title: 'Send the price list', ticket_id: 760, agent_name: null, at: null },
        { source: 'mission', id: 'm1', title: 'Ship the invoice run', ticket_id: null, agent_name: null, at: null },
      ],
      failed: [{ ticket_id: 771, title: 'Launch the autumn blend', agent_name: null, mission_id: 'run-9', opens: 'mission', at: null }],
    })
    render(<NeedsYouWidget />)
    const href = (text: string) => screen.getByText(text).closest('a')?.getAttribute('href')
    // The owner: "it just takes me to the board and I see loads of tickets in review, when one needs me."
    expect(href('Monday dispatch')).toBe('/command-center/board?task_id=760')
    expect(href('Which café?')).toBe('/command-center/board?task_id=612&question=41')
    expect(href('Which vendor?')).toBe('/command-center/questions')     // asked about no ticket
    expect(href('Send the price list')).toBe('/command-center/board?task_id=760&question=11')
    expect(href('Ship the invoice run')).toBe('/missions/m1')                 // at its plan, where Approve is
    expect(href('Launch the autumn blend')).toBe('/missions/run-9')           // a failed mission card: its mission
  })

  it('lists a stuck ticket with why nothing will move it (F246)', () => {
    query.data = waiting({
      stuck: [
        // F274: a step whose mission ended carries the mission, and opens it (the board runs no mission's step).
        { ticket_id: 1408, number: '#0176.9', title: 'Send the café letters', agent_name: 'Content Creator', mission_id: 'run-176', mission_number: '#0176', mission_title: 'Mission: café letters', opens: 'mission', at: null, why: 'mission_ended' },
        { ticket_id: 1290, number: '#0161', title: 'Cash-up check', agent_name: 'Numbers (on my Mac)', mission_id: null, at: null, why: 'no_host' },
        { ticket_id: 1203, number: '#0067', title: 'Order oat milk', agent_name: null, mission_id: null, at: null, why: 'no_agent' },
        { ticket_id: 1380, number: '#0149', title: 'Weekly posts', agent_name: 'Social', mission_id: null, at: null, why: 'not_picked_up' },
      ],
    })
    render(<NeedsYouWidget />)
    expect(screen.getByText('Stuck · 4')).toBeInTheDocument()
    expect(screen.getByText('4 waiting')).toBeInTheDocument()
    const row = (title: string) => screen.getByText(title).closest('a') as HTMLElement
    expect(row('#0176.9 · Send the café letters')).toHaveAttribute('href', '/missions/run-176')
    expect(row('#0176.9 · Send the café letters')).toHaveTextContent('Its mission has ended · Content Creator')
    expect(row('#0161 · Cash-up check')).toHaveTextContent('Waiting for a CLI host that is not online · Numbers (on my Mac)')
    expect(row('#0067 · Order oat milk')).toHaveTextContent('Assigned to no agent · An agent')
    expect(row('#0149 · Weekly posts')).toHaveTextContent('Waiting, but nothing will run it · Social')
  })

  it("names a mission plan's card by its number (F246)", () => {
    query.data = waiting({
      approval: [{ source: 'mission', id: 'run-31', title: 'Autumn menu launch', ticket_id: 1130, number: '#0031', agent_name: null, at: null }],
    })
    render(<NeedsYouWidget />)
    expect(screen.getByText('#0031 · Autumn menu launch').closest('a')).toHaveAttribute('href', '/missions/run-31')
  })

  it("names an approval by its ticket's number and the ticket it lets go ahead (F274)", () => {
    query.data = waiting({
      approval: [{ source: 'grant', id: '1220', title: 'Reply to Ruth at Quayside Pantry', ticket_id: 1438, number: '#0192', agent_name: 'Support Agent', at: null }],
      question: [{ source: 'grant', id: '1178', title: 'Where is the invoice file?', ticket_id: 1401, number: '#0176.1', agent_name: 'Analyst', at: null }],
    })
    render(<NeedsYouWidget />)
    const approval = screen.getByText('#0192 · Reply to Ruth at Quayside Pantry').closest('a') as HTMLElement
    expect(approval).toHaveAttribute('href', '/command-center/board?task_id=1438&question=1220')
    expect(approval).toHaveTextContent('Support Agent')
    expect(screen.getByText('Where is the invoice file?').closest('a')).toHaveTextContent('#0176.1 · Analyst')
  })

  it('lists the steps an ended mission left open as one row that opens the mission (F274)', () => {
    const step = (ticket_id: number, number: string, title: string) => ({
      ticket_id, number, title, agent_name: 'Content Creator', mission_id: 'run-176', mission_number: '#0176',
      mission_title: 'Mission: Guji launch', opens: 'mission' as const, at: null, why: 'mission_ended' as const,
    })
    query.data = waiting({
      stuck: [
        step(1410, '#0176.11', 'Draft the caption'), step(1408, '#0176.9', 'Draft the tasting card'),
        step(1409, '#0176.10', 'Draft the club email'),
        { ticket_id: 1290, number: '#0161', title: 'Cash-up check', agent_name: null, mission_id: null, at: null, why: 'no_host' },
      ],
      failed: [{ ticket_id: 1399, number: '#0176', title: 'Mission: Guji launch', agent_name: null, mission_id: 'run-176', opens: 'mission' as const, at: null }],
    })
    render(<NeedsYouWidget />)
    expect(screen.getByText('Stuck · 4')).toBeInTheDocument()                     // each step still counts
    expect(screen.queryByText(/more →$/)).toBeNull()                              // and all four are listed
    const stuck = within(screen.getByLabelText('Stuck'))
    const mission = stuck.getByText('#0176 · Mission: Guji launch').closest('a') as HTMLElement
    expect(mission).toHaveAttribute('href', '/missions/run-176')
    expect(mission).toHaveTextContent('3 steps left open when it ended: #0176.9, #0176.10, #0176.11')
    expect(stuck.getAllByRole('link').filter((a) => !/→$/.test(a.textContent ?? ''))).toHaveLength(2)   // the mission, #0161
  })

  it("names a step's mission but opens the step, where it is checked (F293)", () => {
    query.data = waiting({
      review: [{
        ticket_id: 1636, number: '#0324.1', title: 'Margin on the Rwanda', agent_name: 'Analyst', mission_id: 'run-324',
        mission_number: '#0324', mission_title: 'Mission: Rwanda launch', opens: 'ticket', at: null,
      }],
    })
    render(<NeedsYouWidget />)
    expect(screen.getByText('#0324.1 · Margin on the Rwanda').closest('a')).toHaveAttribute('href', '/command-center/board?task_id=1636')
  })

  it('lists a failed step and a paused mission as stuck, each opening its mission (F293)', () => {
    query.data = waiting({
      stuck: [
        { ticket_id: 1676, number: '#0352.2', title: 'Welcome email', agent_name: 'Content Creator', mission_id: 'run-352',
          mission_number: '#0352', mission_title: 'Mission: new café', opens: 'mission', at: null, why: 'step_failed' },
        { ticket_id: 1681, number: '#0356', title: 'Mission: January club box', agent_name: null, mission_id: 'run-356',
          mission_number: '#0356', mission_title: 'Mission: January club box', opens: 'mission', at: null, why: 'over_budget' },
        { ticket_id: 1838, number: '#0458', title: 'Mission: Christmas list', agent_name: null, mission_id: 'run-458',
          mission_number: '#0458', mission_title: 'Mission: Christmas list', opens: 'mission', at: null, why: 'out_of_credit' },
        { ticket_id: 1840, number: '#0460', title: 'Mission: Easter menu', agent_name: null, mission_id: 'run-460',
          mission_number: '#0460', mission_title: 'Mission: Easter menu', opens: 'mission', at: null, why: 'limit_asks' },
      ],
    })
    render(<NeedsYouWidget />)
    const row = (title: string) => screen.getByText(title).closest('a') as HTMLElement
    expect(row('#0352.2 · Welcome email')).toHaveAttribute('href', '/missions/run-352')
    expect(row('#0352.2 · Welcome email')).toHaveTextContent("It failed its mission's check, and the mission waits")
    expect(row('#0356 · Mission: January club box')).toHaveAttribute('href', '/missions/run-356')
    expect(row('#0356 · Mission: January club box')).toHaveTextContent('Paused at its budget: raise it or resume')
    expect(row('#0458 · Mission: Christmas list')).toHaveTextContent('Paused: the AI credit ran out. Top up, then resume')
    expect(row('#0460 · Mission: Easter menu')).toHaveTextContent('Paused: the spending limit stopped a step part-way. Resume or cancel')
  })

  it('says how many more a family has than it lists', () => {
    query.data = waiting({ review: [{ ticket_id: 1, title: 'One', agent_name: null, mission_id: null, at: null }] }, { review: 27 })
    render(<NeedsYouWidget />)
    expect(screen.getByText('In review · 27')).toBeInTheDocument()
    expect(screen.getByText('26 more →')).toHaveAttribute('href', '/command-center/board')
  })

  it('hides a family that has nothing', () => {
    query.data = waiting({ approval: [{ source: 'mission', id: 'm1', title: 'Approve me', ticket_id: null, agent_name: null, at: null }] })
    render(<NeedsYouWidget />)
    expect(screen.queryByText(/^Questions ·/)).toBeNull()
    expect(screen.getByText('Approvals · 1')).toBeInTheDocument()
  })

  it('says it could not load instead of "nothing on your plate" (F207)', () => {
    query.isError = true
    render(<NeedsYouWidget />)
    expect(screen.queryByText('Nothing on your plate. Grab a tea.')).toBeNull()
    expect(screen.getByRole('status')).toHaveTextContent('could not be loaded')
  })
})
