'use client'

import { PdlcReviewsPage } from '@/components/pdlc/front/reviews-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function ReviewsPage() {
  return <PdlcPage wide><PdlcReviewsPage /></PdlcPage>
}
