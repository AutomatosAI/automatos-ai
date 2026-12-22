/** PRD-306 — an interview card as the backend writes it (modules/tools/execution/grill_me_card.py). */
import { grillMeCardOfPart } from '../grill-me-card-part'
import type { TurnGrillMeCard } from '@/types'

export const MESSAGE_ID = '0b9d2f6e-1111-4222-8333-444455556666'
export const PART = {
  type: 'grill_me_card@1',
  card_id: 'gm_0a1b2c3d',
  title: 'Confirm rollout defaults',
  context: 'Two decisions before the Playbook.',
  questions: [
    {
      id: 'overrun', prompt: 'How should budget overruns behave?', multi_select: false, allow_other: true,
      options: [
        { id: 'hard_stop', label: 'Hard stop', rationale: 'Prevents runaway spend.', recommended: true },
        { id: 'warn_only', label: 'Alert only', rationale: null, recommended: false },
      ],
    },
    {
      id: 'channels', prompt: 'Who is told?', multi_select: true, allow_other: false,
      options: [
        { id: 'email', label: 'Email', rationale: null, recommended: false },
        { id: 'chat', label: 'Chat', rationale: null, recommended: false },
      ],
    },
  ],
  target_task_id: null,
  target_deliverable_id: null,
  locked: false,
  answers: null,
  answered_by: null,
  answered_at: null,
}
export const ANSWERS = [
  { question_id: 'overrun', selected_option_ids: ['hard_stop'], other_text: null, skipped: false },
  { question_id: 'channels', selected_option_ids: ['email', 'chat'], other_text: null, skipped: false },
]
export const LOCKED_PART = {
  ...PART, locked: true, answers: ANSWERS, answered_by: 'user:5', answered_at: '2026-12-22T21:00:00+00:00',
}

export function cardOf(part: unknown): TurnGrillMeCard {
  const card = grillMeCardOfPart(part, MESSAGE_ID)
  if (!card) throw new Error('the fixture is not a card')
  return card
}
