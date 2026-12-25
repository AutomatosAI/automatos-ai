import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'

import { WORKFLOWS_HREF } from '@/lib/workflow-links'

export function BackToWorkflows() {
  return (
    <Link href={WORKFLOWS_HREF as any} className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground">
      <ArrowLeft className="h-4 w-4" aria-hidden="true" /> All workflows
    </Link>
  )
}
