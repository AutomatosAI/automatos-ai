'use client'

/**
 * PRD-239 S6c — the side column of Session mode: the two folders the stack was started with, each with its state
 * in one line (set and allowed, not allowed by the computer yet, or not set), the `.env` lines that set them with a
 * copy button, and how a session signs in. Read once; nothing here takes part in Save.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import { cn } from '@/lib/utils'
import {
  COPY_ENV_LINES, DELIVERABLES_LINE, DELIVERABLES_TITLE, LOGIN_LINE, LOGIN_TITLE, PROJECTS_AFTER, PROJECTS_ENV_LINE,
  PROJECTS_LINE, PROJECTS_TITLE,
} from './copy'
import { CopyLine } from './copy-line'
import { describeDeliverablesRoot, describeProjectsFolder, envLinesFor } from './session-mode-state'
import type { FolderState, SessionModeSettings } from './session-mode-state'

const TONE_CLASS: Readonly<Record<FolderState['tone'], string>> = {
  ok: 'border-l-2 border-success pl-2 text-foreground',
  warn: 'border-l-2 border-warning pl-2 text-foreground',
  muted: 'text-muted-foreground',
}
const LINE = 'm-0 text-[13px] leading-normal text-muted-foreground'

function StateLine({ state, testId }: { readonly state: FolderState; readonly testId: string }) {
  return <p className={cn('m-0 text-[13px] font-medium leading-normal', TONE_CLASS[state.tone])} data-testid={testId}>{state.text}</p>
}

export function SessionModeSide({ settings }: { readonly settings: SessionModeSettings | undefined }) {
  return (
    <>
      <SideCard title={PROJECTS_TITLE} testId="projects-folder">
        <StateLine state={describeProjectsFolder(settings)} testId="projects-folder-state" />
        <p className={LINE}>{PROJECTS_LINE}</p>
        <p className={LINE}>{PROJECTS_ENV_LINE}</p>
        <CopyLine value={envLinesFor(settings)} label={COPY_ENV_LINES} testId="projects-env-lines" />
        <p className={LINE}>{PROJECTS_AFTER}</p>
      </SideCard>
      <SideCard title={DELIVERABLES_TITLE} testId="deliverables-root">
        <StateLine state={describeDeliverablesRoot(settings)} testId="deliverables-root-state" />
        <p className={LINE}>{DELIVERABLES_LINE}</p>
      </SideCard>
      <SideCard title={LOGIN_TITLE} testId="session-login">
        <p className={LINE}>{LOGIN_LINE}</p>
      </SideCard>
    </>
  )
}
