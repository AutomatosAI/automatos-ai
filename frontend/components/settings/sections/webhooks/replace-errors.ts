/**
 * PRD-293 US-409 — the sentences a failed Replace address says, from what the two routes can answer.
 *
 * Preview (`GET …/webhook-address/replace-preview`): a refusal the server wrote for the person (a 4xx, such as a
 * role that may not manage the workspace) is said after our line; anything else is our line alone.
 *
 * Replace (`POST …/webhook-address/replace`): a closed sign-in prompt says so and that nothing was replaced; a
 * 429 says when the person can try again, from its `Retry-After` seconds in whole minutes rounded up, when the
 * error carries the answer's headers, and otherwise the server's own sentence; any other failure is said as the
 * API-keys screen says it (`themeErrorMessage`). Each is a `DraftRefusal`, so the confirm box shows it as it is.
 */
import { DraftRefusal } from "@/components/shared/page/draft/draft-model";
import { STEP_UP_CANCELLED_MESSAGE, isStepUpCancelled, themeErrorMessage } from "@/lib/theme-host/api";
import { NOT_REPLACED, PREVIEW_FAILED, limitedLine } from "./copy";

const CLIENT_ERROR_MIN = 400;
const SERVER_ERROR_MIN = 500;
const TOO_MANY_REQUESTS = 429;
const RETRY_AFTER_HEADER = "Retry-After";
const SECONDS_PER_MINUTE = 60;

function statusOf(error: unknown): number | undefined {
  const status = typeof error === "object" && error !== null ? (error as { status?: unknown }).status : undefined;
  return typeof status === "number" ? status : undefined;
}

/** Whole minutes until the limit lets a replace through, rounded up; null when the answer did not say. */
function retryAfterMinutes(error: unknown): number | null {
  const headers = typeof error === "object" && error !== null ? (error as { headers?: unknown }).headers : undefined;
  const raw = headers instanceof Headers ? headers.get(RETRY_AFTER_HEADER) : null;
  const seconds = raw === null ? Number.NaN : Number(raw);
  return Number.isFinite(seconds) && seconds > 0 ? Math.ceil(seconds / SECONDS_PER_MINUTE) : null;
}

/** The sentence for a preview that did not load. */
export function previewFailure(error: unknown): string {
  const status = statusOf(error);
  const serverSaid = status !== undefined && status >= CLIENT_ERROR_MIN && status < SERVER_ERROR_MIN;
  return serverSaid ? `${PREVIEW_FAILED} ${themeErrorMessage(error)}` : PREVIEW_FAILED;
}

function replaceSentence(error: unknown): string {
  if (isStepUpCancelled(error)) return `${STEP_UP_CANCELLED_MESSAGE} ${NOT_REPLACED}`;
  if (statusOf(error) === TOO_MANY_REQUESTS) {
    const minutes = retryAfterMinutes(error);
    return `${minutes === null ? themeErrorMessage(error) : limitedLine(minutes)} ${NOT_REPLACED}`;
  }
  return themeErrorMessage(error);
}

/** A failed replace as the refusal the confirm box shows. */
export function replaceRefusal(error: unknown): DraftRefusal {
  return new DraftRefusal(replaceSentence(error));
}
