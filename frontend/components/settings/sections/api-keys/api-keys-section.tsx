"use client";

/**
 * PRD-293 US-409 — Settings → API keys (Developer; owners and admins, hosted and enterprise): the keys a developer
 * uses to call this workspace's API. A list section: the keys in the main column, what is in use in the side
 * column, "Create API key" in the head (./api-keys-head-action.tsx). Nothing here is saved with a Save bar: making
 * a key, changing a server key's models and revoking a key each happen at once, through their own boxes.
 *
 * The list is the route's answer only: a key's name, prefix, type, scopes and dates. A key's value is shown once,
 * when it is made, and never again.
 */
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { SectionFrame } from "@/components/settings/parts/section-frame";
import type { LoadingCards } from "@/components/settings/parts/section-frame";
import { sectionReadOf } from "@/components/settings/parts/section-read";
import type { SectionBodyProps } from "@/components/settings/shell/section-bodies";
import { FAILED_DETAIL } from "./copy";
import { EditKeyModelsDialog } from "./edit-key-models-dialog";
import { KeyFacts } from "./key-facts";
import { KeyListCard } from "./key-list-card";
import { useApiKeysRead, useReloadKeys } from "./use-api-keys-read";
import { useEditKeyModels } from "./use-edit-key-models";

const LOADING_CARDS: LoadingCards = { main: 1, side: 2 };

export function ApiKeysSection({ readOnly }: SectionBodyProps) {
  const keys = useApiKeysRead();
  const reload = useReloadKeys();
  const editModels = useEditKeyModels(reload);
  const list: readonly SdkApiKey[] | undefined = keys.data;
  return (
    <>
      <SectionFrame
        section="api-keys" readOnly={readOnly} read={sectionReadOf([keys], FAILED_DETAIL)} loadingCards={LOADING_CARDS}
        main={list ? (
          <KeyListCard keys={list} readOnly={readOnly} onEditModels={editModels.open} onRevoked={reload} />
        ) : null}
        side={list ? <KeyFacts keys={list} /> : null}
      />
      {!readOnly && <EditKeyModelsDialog edit={editModels} />}
    </>
  );
}
