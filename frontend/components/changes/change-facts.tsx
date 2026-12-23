/**
 * PRD-316 §4.3 — every field of the exact change, with the document it came from. A field that this page does not
 * show is refused before it gets here (`lib/changes/approval.ts`).
 */
import type { ReactNode } from 'react'

import type { ChangeDocument, ReadChange } from '@/lib/changes/approval'
import { visible } from '@/lib/changes/visible'
import { cn } from '@/lib/utils'

import { AS_WRITTEN } from './as-written'
import { DiffText } from './diff-text'
import { RISK_WORDS, WORKED_OUT_AGAIN, lengthWords } from './words'

function Fact({ name, children }: { readonly name: string; readonly children: ReactNode }) {
  return (
    <div className="grid gap-x-3 gap-y-0.5 sm:grid-cols-[9rem_1fr] sm:items-baseline">
      <dt className="text-xs text-muted-foreground">{name}</dt>
      <dd className="m-0 min-w-0 whitespace-pre-wrap break-words text-sm">{children}</dd>
    </div>
  )
}

const Code = ({ children }: { readonly children: string }) => <code className={cn('break-all font-mono text-xs', AS_WRITTEN)}>{visible(children)}</code>

function Target({ document }: { readonly document: ChangeDocument }) {
  const { target, template, params } = document
  return (
    <>
      <Fact name="Where"><Code>{target.resource}</Code></Fact>
      <Fact name={target.paths.length === 1 ? 'File' : 'Files'}>
        {target.paths.map((path) => <div key={path}><Code>{path}</Code></div>)}
      </Fact>
      <Fact name="Template"><Code>{template}</Code></Fact>
      {Object.entries(params).map(([name, value]) => <Fact key={name} name={visible(name)}><Code>{String(value)}</Code></Fact>)}
      <Fact name="What it could affect">{visible(document.blast_radius)}</Fact>
      <Fact name="Risk">{RISK_WORDS[document.risk]}</Fact>
    </>
  )
}

function Check({ verify }: Pick<ChangeDocument, 'verify'>) {
  return (
    <>
      <Fact name="Then it checks"><Code>{verify.query}</Code></Fact>
      <Fact name="It worked if"><Code>{verify.pass_if}</Code>{` for ${lengthWords(verify.window_seconds)}. If not, it is undone.`}</Fact>
    </>
  )
}

function Record({ read }: { readonly read: ReadChange }) {
  const { document, hash } = read
  return (
    <details className="text-xs">
      <summary className="cursor-pointer text-muted-foreground">The full record, as it is signed</summary>
      <dl className="m-0 mt-2 space-y-1.5">
        <Fact name="Hash"><Code>{hash}</Code></Fact>
        <Fact name="Ticket">{visible(document.ticket)}</Fact>
        <Fact name="Option">{visible(document.option)}</Fact>
        <Fact name="Proposed by">{visible(document.proposed_by)}</Fact>
        <Fact name="Applied through">{visible(document.target.adapter)}</Fact>
        <Fact name="Expects"><Code>{document.target.expects}</Code></Fact>
        <Fact name="Patch"><Code>{document.change.patch}</Code></Fact>
        <Fact name="Patch to undo it"><Code>{document.rollback.patch}</Code></Fact>
      </dl>
      <pre className={cn('mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-all rounded-lg border border-border bg-secondary/30 p-2 font-mono', AS_WRITTEN)} data-testid="change-record">
        {visible(JSON.stringify(document, null, 2))}
      </pre>
    </details>
  )
}

export function ChangeFacts({ read }: { readonly read: ReadChange }) {
  const { document } = read
  return (
    <div className="space-y-4" data-testid="change-facts">
      <dl className="m-0 space-y-1.5"><Target document={document} /></dl>
      <DiffText title="The exact change" text={document.change.rendered} />
      <dl className="m-0 space-y-1.5"><Check verify={document.verify} /></dl>
      <DiffText title="How it is undone" text={document.rollback.rendered} />
      <p className="m-0 text-xs text-muted-foreground">{WORKED_OUT_AGAIN}</p>
      <Record read={read} />
    </div>
  )
}
