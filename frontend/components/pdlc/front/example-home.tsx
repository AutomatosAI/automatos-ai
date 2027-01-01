'use client'

import { Button } from '@/components/ui/button'
import type { PdlcHome } from '@/lib/api/pdlc-words'
import { cn } from '@/lib/utils'
import { EveryDay, waitingWords, type EveryDayLinks } from './every-day'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { FRONT_BUTTON } from './front-parts'

/** Made-up apps and people. Nothing here comes from the server, and nothing here is asked of it. */
const EXAMPLE: PdlcHome = {
  waiting: [
    {
      run_id: 'example-1',
      href: '',
      app: { id: 'portal', name: 'Customer Portal' },
      what: 'add card payments',
      made_by: 'Sam',
      at: null,
      verdict: 'not_yet',
      headline: "Don't release this yet",
      why: '2 tests failed: signing in with a saved password, and signing in after a password reset.',
      action: 'See what to do',
    },
    {
      run_id: 'example-2',
      href: '',
      app: { id: 'tracker', name: 'Order Tracker' },
      what: 'new address form',
      made_by: 'Priya',
      at: null,
      verdict: 'safe',
      headline: 'Ready to approve',
      why: 'None of its 48 tests failed. It needs your approval.',
      action: 'Review and approve',
    },
  ],
  waiting_total: 2,
  checking: [],
  apps: [
    { id: 'portal', name: 'Customer Portal', href: '', state: 'working', text: 'Working. Last released on Tuesday.' },
    { id: 'tracker', name: 'Order Tracker', href: '', state: 'working', text: 'Working. Last released on 19 December.' },
    { id: 'labels', name: 'Warehouse Labels', href: '', state: 'checking', text: 'Not checked yet. The first check is running.' },
  ],
  finished: [
    { text: 'Faster search went live in Customer Portal on Tuesday, approved by Priya.', at: null, href: '' },
    { text: 'Holiday banner was sent back to Sam on Monday.', at: null, href: '1' },
  ],
}

/** The look of a button, with nothing to press: the example is a picture of the page. */
function drawnButton(label: string) {
  return (
    <span className={cn(FRONT_BUTTON, 'inline-flex w-full items-center justify-center border border-dashed border-muted-foreground font-medium text-muted-foreground sm:w-auto')}>
      {label}
    </span>
  )
}

const NO_LINKS: EveryDayLinks = {
  button: (_href, label) => drawnButton(label),
  link: (_href, label, className) => <span className={cn(className, 'no-underline hover:no-underline')}>{label}</span>,
}

/** "See what it looks like when it is set up": the every-day page with made-up apps, clearly marked. */
export function ExampleHome({ onBack }: { readonly onBack: () => void }) {
  return (
    <>
      <FrontHeader title="Apps, as an example" lede={waitingWords(EXAMPLE.waiting_total)} />
      <div role="note" className="flex flex-wrap items-center justify-between gap-4 rounded-[10px] border border-info/50 bg-info/10 px-4 py-4 sm:px-6">
        <p className="min-w-0 flex-[1_1_240px]">
          <strong className="font-semibold">This is an example.</strong> The apps and people are made up, and its buttons do nothing.
        </p>
        <Button type="button" variant="outline" className={FRONT_BUTTON} onClick={onBack}>Close the example</Button>
      </div>
      <EveryDay home={EXAMPLE} links={NO_LINKS} />
    </>
  )
}
