'use client'

import { BookOpen } from 'lucide-react'
import { useSearchParams } from 'next/navigation'
import { MainLayout } from '@/components/layout/main-layout'
import { ExecutionKitchen } from '@/components/workflows/execution-kitchen'
import { useGoBack } from '@/components/workflows/use-go-back'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/shared'
import { COMMAND_CENTER_HREF } from '@/lib/command-center/sections'

export default function ExecutionPage() {
  const searchParams = useSearchParams()
  const goBack = useGoBack(COMMAND_CENTER_HREF)

  const executionId = searchParams.get('id')
  const recipeId = searchParams.get('recipeId')

  // A run is read under its Playbook, so a link that names only one of the two opens nothing.
  if (!executionId || !recipeId) {
    return (
      <MainLayout>
        <EmptyState
          icon={BookOpen}
          title="This link does not name a Playbook run"
          description="Open the run again from Activity in the Command Center."
          action={<Button onClick={goBack}>Back</Button>}
        />
      </MainLayout>
    )
  }

  return (
    <MainLayout>
      <ExecutionKitchen
        workflowId={0}
        onBack={goBack}
        executionType="recipe"
        recipeExecutionId={executionId}
        recipeId={recipeId}
        recipeSteps={[]}
        eyebrow="Command Center · live run"
      />
    </MainLayout>
  )
}
