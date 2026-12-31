import { redirect } from 'next/navigation'

export const dynamic = 'force-dynamic'

// Legacy route. Hosting is at `/pdlc/targets`.
export default function PdlcClustersPage() {
  redirect('/pdlc/targets')
}
