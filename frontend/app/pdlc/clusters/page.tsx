import { redirect } from 'next/navigation'

export const dynamic = 'force-dynamic'

// Legacy route. Canonical PDLC Deploy Targets URL is `/pdlc/targets`.
export default function PdlcClustersPage() {
  redirect('/pdlc/targets')
}
