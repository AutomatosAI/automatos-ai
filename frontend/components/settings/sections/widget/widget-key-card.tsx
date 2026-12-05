'use client'

/**
 * PRD-293 US-409 — where the widget's public key is: made and kept under Settings → API keys. This section shows
 * no key.
 */
import Link from 'next/link'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { cn } from '@/lib/utils'
import { KEY_LINE, KEY_LINK, KEY_TITLE } from './copy'
import { WIDGET_KEY_HREF } from './site-address'

export function WidgetKeyCard() {
  return (
    <SideCard title={KEY_TITLE} testId="widget-key">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">
        {KEY_LINE}{' '}
        <Link href={WIDGET_KEY_HREF} className={cn('rounded-sm text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)}>
          {KEY_LINK}
        </Link>
        .
      </p>
    </SideCard>
  )
}
