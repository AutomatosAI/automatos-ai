/**
 * Several reads behind one page of figures, each allowed to fail on its own (PRD-315 3.5).
 *
 * A read that failed is null in `data` and true in `failed`, so its figures are drawn as a dash and never as 0.
 * When none of them answered, or the one the page is built on (`needs`) did not, there is nothing to draw: the
 * whole read throws, and the page shows its error.
 */
type Reads = Readonly<Record<string, () => Promise<unknown>>>

export type PartData<R extends Reads> = { readonly [Name in keyof R]: Awaited<ReturnType<R[Name]>> | null }
export type PartFailed<R extends Reads> = { readonly [Name in keyof R]: boolean }

export interface Parts<R extends Reads> {
  readonly data: PartData<R>
  readonly failed: PartFailed<R>
  readonly someFailed: boolean
}

function warn(name: string, reason: unknown): void {
  console.warn(`[Analytics] The ${name} read failed:`, reason instanceof Error ? reason.message : reason)
}

export async function readParts<R extends Reads>(reads: R, needs?: keyof R & string): Promise<Parts<R>> {
  const names = Object.keys(reads)
  // Each call in a `then`, so one that throws at once fails alone.
  const answers = await Promise.allSettled(names.map((name) => Promise.resolve().then(() => reads[name]())))
  const refusals = answers.flatMap((answer, index) =>
    answer.status === 'rejected' ? [{ name: names[index], reason: answer.reason as unknown }] : [])
  refusals.forEach(({ name, reason }) => warn(name, reason))
  const essential = refusals.find((refusal) => refusal.name === needs)
  if (essential) throw essential.reason
  if (names.length > 0 && refusals.length === names.length) throw refusals[0].reason

  const entries = answers.map((answer, index) =>
    [names[index], answer.status === 'fulfilled' ? answer.value ?? null : null] as const)
  const failures = names.map((name, index) => [name, answers[index].status === 'rejected'] as const)
  return {
    data: Object.fromEntries(entries) as PartData<R>,
    failed: Object.fromEntries(failures) as PartFailed<R>,
    someFailed: refusals.length > 0,
  }
}
