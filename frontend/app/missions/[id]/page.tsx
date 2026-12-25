import { MainLayout } from '@/components/layout/main-layout'
import { MissionOrRun } from '@/components/workflow-engine/mission-or-run'
import { MissionDetailPage } from '@/components/missions/mission-detail-page'

export default async function MissionDetailRoute({
  params,
}: {
  params: Promise<{ id: string }>
}) {
  const { id } = await params

  return (
    <MainLayout>
      <MissionOrRun missionId={id}>
        <MissionDetailPage missionId={id} />
      </MissionOrRun>
    </MainLayout>
  )
}
