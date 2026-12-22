'use client'

/**
 * Studio Assignments hub.
 *
 * Editorial top → "Start something", one slim row → Playbooks/Missions
 * flip tabs (URL-synced via ?tab=) → the matching Body component
 * (PlaybooksBody / MissionsBody), right under the tab that picks it.
 *
 * Awaiting-approval missions surface inside the Missions tab via the
 * "Needs your call" group in MissionsBody's Grouped view, so the hub
 * doesn't render a separate cards section above the tabs.
 */

import { useCallback, useState } from 'react'
import { useRouter, useSearchParams, usePathname } from 'next/navigation'
import dynamic from 'next/dynamic'

import { useTabStripScroll } from '@/hooks/use-tab-strip-scroll'
import { useMissions } from '@/hooks/use-missions-api'
import { useWorkflowPlaybooks } from '@/hooks/use-playbook-api'

import { PLAN_HREF, StartSomething, type StartType } from '../start-something'
import { MissionsBody } from './missions-body'
import { PlaybooksBody } from './playbooks-body'
import { RunPlaybookDialog } from './run-playbook-dialog'

const CreateMissionModal = dynamic(
  () => import('@/components/missions/create-mission-modal').then((m) => m.CreateMissionModal),
  { ssr: false },
)
const CreatePlaybookModal = dynamic(
  () => import('@/components/workflows/create-playbook-modal').then((m) => m.CreatePlaybookModal),
  { ssr: false },
)
const CreateTaskDialog = dynamic(
  () => import('@/components/activity/board/create-task-dialog').then((m) => m.CreateTaskDialog),
  { ssr: false },
)

type Tab = 'playbooks' | 'missions'

export function StudioAssignmentsHub() {
  const router = useRouter()
  const pathname = usePathname()
  const searchParams = useSearchParams()

  const tabParam = (searchParams?.get('tab') as Tab | null) ?? null
  const tab: Tab = tabParam === 'missions' || tabParam === 'playbooks' ? tabParam : 'playbooks'

  const [missionOpen, setMissionOpen] = useState(false)
  const [playbookOpen, setPlaybookOpen] = useState(false)
  const [taskOpen, setTaskOpen] = useState(false)

  // The same strip behaviour as the Command Centre — one hook, not a copy.
  const tabStrip = useTabStripScroll(tab)

  // One row is enough: the count is the server's total, however many the list holds (PRD-315 2.30).
  const { data: missionData } = useMissions({ limit: 1 })
  const { data: playbookData } = useWorkflowPlaybooks({ limit: 1 })

  const missionCount = missionData?.total ?? missionData?.missions?.length ?? 0
  const totalPlaybooks =
    (playbookData as { total?: number; items?: unknown[] } | undefined)?.total ??
    (playbookData as { items?: unknown[] } | undefined)?.items?.length ??
    0

  const setTab = useCallback(
    (next: Tab) => {
      const params = new URLSearchParams(searchParams?.toString() ?? '')
      params.set('tab', next)
      router.push(`${pathname}?${params.toString()}` as any, { scroll: false })
    },
    [pathname, router, searchParams],
  )

  // F242: the library's Run lands here (/playbooks?id=… forwards to
  // ?tab=playbooks&id=…), as does a link to a playbook. Its dialog runs it,
  // with a "Wait for me" switch; closing it drops the id from the address.
  const runAddress = tab === 'playbooks' ? searchParams?.get('id') ?? null : null
  const closeRun = useCallback(() => {
    const params = new URLSearchParams(searchParams?.toString() ?? '')
    params.delete('id')
    router.replace(`${pathname}?${params.toString()}` as any, { scroll: false })
  }, [pathname, router, searchParams])

  const handleStart = useCallback(
    (type: StartType) => {
      if (type === 'mission') setMissionOpen(true)
      else if (type === 'playbook') setPlaybookOpen(true)
      else if (type === 'task') setTaskOpen(true)
      else if (type === 'plan') router.push(PLAN_HREF)
    },
    [router],
  )

  return (
    <div className="cc-page">
      {/* Editorial top, with no actions of its own: "+ New mission" would
          repeat the Mission button in the row below. */}
      <div className="cc-headrow">
        <div className="cc-head">
          <p className="cc-eyebrow">The work · pilot · {missionCount} op</p>
          <h1 className="cc-h1">Assignments</h1>
          <p className="cc-sub">
            Plan, schedule, and orchestrate work for your crew. Start something
            new — or pick up what’s running.
          </p>
        </div>
      </div>

      <StartSomething onPick={handleStart} />

      {/* Flip tabs: right above the list they change (PRD-315 4.8). */}
      <nav className="cc-tabs" aria-label="Assignments sections" ref={tabStrip}>
        <button
          type="button"
          className={`cc-tab${tab === 'playbooks' ? ' active' : ''}`}
          aria-current={tab === 'playbooks' ? 'page' : undefined}
          onClick={() => setTab('playbooks')}
        >
          <span>Playbooks</span>
          {totalPlaybooks > 0 && <span className="cc-tab-ct">{totalPlaybooks}</span>}
        </button>
        <button
          type="button"
          className={`cc-tab${tab === 'missions' ? ' active' : ''}`}
          aria-current={tab === 'missions' ? 'page' : undefined}
          onClick={() => setTab('missions')}
        >
          <span>Missions</span>
          {missionCount > 0 && <span className="cc-tab-ct">{missionCount}</span>}
        </button>
      </nav>

      {/* Tab body */}
      {tab === 'playbooks' ? (
        <PlaybooksBody onCreate={() => setPlaybookOpen(true)} />
      ) : (
        <MissionsBody onCreate={() => setMissionOpen(true)} />
      )}

      <CreateMissionModal open={missionOpen} onOpenChange={setMissionOpen} />
      <CreatePlaybookModal
        open={playbookOpen}
        onClose={() => setPlaybookOpen(false)}
      />
      <CreateTaskDialog open={taskOpen} onOpenChange={setTaskOpen} />
      {runAddress && <RunPlaybookDialog key={runAddress} address={runAddress} onClose={closeRun} />}
    </div>
  )
}
