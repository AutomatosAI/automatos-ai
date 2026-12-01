{{/*
The enterprise model lock on your own model server (PRD-285 US-302): edition.enterprise.models with
provider "own_server" and the ownServer block. automatos.validateEnterpriseModels calls the checks,
and automatos.enterpriseModelsEnv the settings, both in _enterprise_api.tpl. chat, default, system
and embedding keep PRD-284's meaning: the allowed chat models are ownServer.models' ids, default and
system name one of them, and the embedding model is ownServer.embedding.model. The server's keys
are never values: automatos.apiEnv reads OWN_MODEL_API_KEY and OWN_MODEL_EMBEDDING_API_KEY from the
Secret existingSecret names, as optional keys, locked or not.
*/}}

{{/*
A positive whole number written without quotes, as its digits; nothing for anything else (0, a
fraction, a negative number, text, true). Called with the value.
*/}}
{{- define "automatos.positiveWhole" -}}
{{- if or (kindIs "int" .) (kindIs "int64" .) (kindIs "float64" .) -}}
{{- if and (gt (float64 .) 0.0) (eq (float64 (int64 .)) (float64 .)) -}}
{{- int64 . -}}
{{- end -}}
{{- end -}}
{{- end }}

{{/* "true" when ownServer.embedding.dimension is given: neither left out, empty nor 0. Called with the value. */}}
{{- define "automatos.ownServerDimensionSet" -}}
{{- if and (not (kindIs "invalid" .)) (not (has (toString . | trim) (list "" "0"))) -}}
true
{{- end -}}
{{- end }}

{{/* "true" when any value under edition.enterprise.models.ownServer is set (after its shape is checked). */}}
{{- define "automatos.ownServerSet" -}}
{{- $ownServer := ((.Values.edition.enterprise | default dict).models | default dict).ownServer | default dict -}}
{{- $embedding := $ownServer.embedding | default dict -}}
{{- if or (toString ($ownServer.address | default "") | trim) (gt (len ($ownServer.models | default list)) 0) (toString ($embedding.address | default "") | trim) (toString ($embedding.model | default "") | trim) (include "automatos.ownServerDimensionSet" $embedding.dimension) -}}
true
{{- end -}}
{{- end }}

{{/* The shape of edition.enterprise.models.ownServer, whatever the provider: maps, lists and strings where they belong, and no key the chart does not read. */}}
{{- define "automatos.validateOwnServerShape" -}}
{{- $raw := ((.Values.edition.enterprise | default dict).models | default dict).ownServer -}}
{{- if not (or (kindIs "invalid" $raw) (kindIs "map" $raw)) }}
{{- fail "edition.enterprise.models.ownServer must be a map of address, models and embedding" }}
{{- end }}
{{- $ownServer := $raw | default dict -}}
{{- range $key := keys $ownServer | sortAlpha }}
{{- if not (has $key (list "address" "models" "embedding")) }}
{{- fail (printf "edition.enterprise.models.ownServer.%s is not a supported key: supported keys are address, models and embedding" $key) }}
{{- end }}
{{- end }}
{{- if not (or (kindIs "invalid" $ownServer.address) (kindIs "string" $ownServer.address)) }}
{{- fail "edition.enterprise.models.ownServer.address must be a string" }}
{{- end }}
{{- if not (or (kindIs "invalid" $ownServer.models) (kindIs "slice" $ownServer.models)) }}
{{- fail "edition.enterprise.models.ownServer.models must be a list of models, each with id and contextWindow" }}
{{- end }}
{{- range $entry := $ownServer.models | default list }}
{{- if not (kindIs "map" $entry) }}
{{- fail "edition.enterprise.models.ownServer.models entries must be maps of id, contextWindow, maxOutputTokens, tools and vision" }}
{{- end }}
{{- range $key := keys $entry | sortAlpha }}
{{- if not (has $key (list "id" "contextWindow" "maxOutputTokens" "tools" "vision")) }}
{{- fail (printf "edition.enterprise.models.ownServer.models.%s is not a supported key: supported keys are id, contextWindow, maxOutputTokens, tools and vision" $key) }}
{{- end }}
{{- end }}
{{- end }}
{{- $embeddingRaw := $ownServer.embedding -}}
{{- if not (or (kindIs "invalid" $embeddingRaw) (kindIs "map" $embeddingRaw)) }}
{{- fail "edition.enterprise.models.ownServer.embedding must be a map of address, model and dimension" }}
{{- end }}
{{- $embedding := $embeddingRaw | default dict -}}
{{- range $key := keys $embedding | sortAlpha }}
{{- if not (has $key (list "address" "model" "dimension")) }}
{{- fail (printf "edition.enterprise.models.ownServer.embedding.%s is not a supported key: supported keys are address, model and dimension" $key) }}
{{- end }}
{{- end }}
{{- range $field := list "address" "model" }}
{{- $value := index $embedding $field }}
{{- if not (or (kindIs "invalid" $value) (kindIs "string" $value)) }}
{{- fail (printf "edition.enterprise.models.ownServer.embedding.%s must be a string" $field) }}
{{- end }}
{{- end }}
{{- end }}

{{/*
The largest size a model may be given, in tokens: the API's MAX_SIZE_TOKENS
(orchestrator/core/llm/own_server_models.py).
*/}}
{{- define "automatos.ownServerMaxSizeTokens" -}}
10000000
{{- end }}

{{/*
A model server's address: http or https with a host, no user name or password before the host, and
no ? part, # part or whitespace anywhere, since a key in the address would be a chart value. Called
with (list <value's name> <setting> <address>).
*/}}
{{- define "automatos.validateOwnServerAddress" -}}
{{- $name := index . 0 -}}
{{- $setting := index . 1 -}}
{{- $authority := regexFind `(?i)^https?://[^/?#\s]+` (index . 2) -}}
{{- if not $authority }}
{{- fail (printf "%s must be an http or https address with a host, with /v1 where the server needs it (%s)" $name $setting) }}
{{- end }}
{{- if contains "@" $authority }}
{{- fail (printf "%s must not hold a user name or password (an @ before the host): give the address alone, and put a key in the Secret existingSecret names" $name) }}
{{- end }}
{{- if regexMatch `[?#\s]` (index . 2) }}
{{- fail (printf "%s must not hold a ? part, a # part or whitespace (%s): give the address alone, and put a key in the Secret existingSecret names" $name $setting) }}
{{- end }}
{{- end }}

{{/*
One model's sizes, as the API judges them (size_refusal): each at most
automatos.ownServerMaxSizeTokens, and maxOutputTokens, when given, less than contextWindow. Called
with (list <id> <entry>), once both sizes are known to be positive whole numbers or left out.
*/}}
{{- define "automatos.validateOwnServerModelSizes" -}}
{{- $id := index . 0 -}}
{{- $entry := index . 1 -}}
{{- $most := include "automatos.ownServerMaxSizeTokens" . | atoi -}}
{{- $window := include "automatos.positiveWhole" $entry.contextWindow | atoi -}}
{{- $maxOutput := include "automatos.positiveWhole" $entry.maxOutputTokens -}}
{{- if or (gt $window $most) (and $maxOutput (gt (atoi $maxOutput) $most)) }}
{{- fail (printf "edition.enterprise.models.ownServer.models: %q contextWindow and maxOutputTokens must each be at most 10,000,000 tokens (OWN_MODEL_MODELS): the API refuses to start otherwise" $id) }}
{{- end }}
{{- if and $maxOutput (ge (atoi $maxOutput) $window) }}
{{- fail (printf "edition.enterprise.models.ownServer.models: %q maxOutputTokens must be less than its contextWindow, so the model has room to read (OWN_MODEL_MODELS): the API refuses to start otherwise" $id) }}
{{- end }}
{{- end }}

{{/*
The models on your own server (OWN_MODEL_MODELS), as the API reads them: at least one, each with an
id (no whitespace or comma, since ENTERPRISE_ALLOWED_MODELS joins them with commas; no control
character; at most 255 characters) given once, and a contextWindow, which is never guessed;
maxOutputTokens a positive whole number less than contextWindow, and tools and vision true or false,
when given. Each size is at most automatos.ownServerMaxSizeTokens. The API refuses the lock at start
when an allowed model's entry is refused. Its room-to-read rule is not mirrored here: its two
settings (OWN_MODEL_MIN_INPUT_TOKENS, CONTEXT_FIT_MARGIN) can be changed in `config`.
*/}}
{{- define "automatos.validateOwnServerModels" -}}
{{- $ownServer := ((.Values.edition.enterprise | default dict).models | default dict).ownServer | default dict -}}
{{- $list := $ownServer.models | default list -}}
{{- if eq (len $list) 0 }}
{{- fail "edition.enterprise.models.ownServer.models must list at least one model when edition.enterprise.models.provider is \"own_server\" (OWN_MODEL_MODELS, ENTERPRISE_ALLOWED_MODELS)" }}
{{- end }}
{{- $ids := list }}
{{- range $entry := $list }}
{{- $id := toString ($entry.id | default "") | trim }}
{{- if not $id }}
{{- fail "edition.enterprise.models.ownServer.models entries each need an id, the server's own name for the model (OWN_MODEL_MODELS)" }}
{{- end }}
{{- if not (regexMatch `^[^,\s]+$` $id) }}
{{- fail "edition.enterprise.models.ownServer.models ids must be the server's own names for the models, with no whitespace or commas (OWN_MODEL_MODELS, ENTERPRISE_ALLOWED_MODELS)" }}
{{- end }}
{{- if regexMatch `[\x00-\x1f\x7f-\x9f]` $id }}
{{- fail "edition.enterprise.models.ownServer.models ids must hold no control character (OWN_MODEL_MODELS): the API refuses to start otherwise" }}
{{- end }}
{{- if not (regexMatch `^.{1,255}$` $id) }}
{{- fail "edition.enterprise.models.ownServer.models ids must be at most 255 characters (OWN_MODEL_MODELS): the API refuses to start otherwise" }}
{{- end }}
{{- if has $id $ids }}
{{- fail (printf "edition.enterprise.models.ownServer.models lists %q twice: list each model once (OWN_MODEL_MODELS)" $id) }}
{{- end }}
{{- $ids = append $ids $id }}
{{- if kindIs "invalid" $entry.contextWindow }}
{{- fail (printf "edition.enterprise.models.ownServer.models: %q needs contextWindow, how many tokens the model reads (OWN_MODEL_MODELS): it is never guessed" $id) }}
{{- end }}
{{- if not (include "automatos.positiveWhole" $entry.contextWindow) }}
{{- fail (printf "edition.enterprise.models.ownServer.models: %q contextWindow must be a positive whole number of tokens, written without quotes (OWN_MODEL_MODELS)" $id) }}
{{- end }}
{{- if and (not (kindIs "invalid" $entry.maxOutputTokens)) (not (include "automatos.positiveWhole" $entry.maxOutputTokens)) }}
{{- fail (printf "edition.enterprise.models.ownServer.models: %q maxOutputTokens must be a positive whole number of tokens, written without quotes, or left out (OWN_MODEL_MODELS)" $id) }}
{{- end }}
{{- include "automatos.validateOwnServerModelSizes" (list $id $entry) }}
{{- range $flag := list "tools" "vision" }}
{{- $value := index $entry $flag }}
{{- if not (or (kindIs "invalid" $value) (kindIs "bool" $value)) }}
{{- fail (printf "edition.enterprise.models.ownServer.models: %q %s must be true or false, written without quotes, or left out (OWN_MODEL_MODELS)" $id $flag) }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}

{{/*
The embedder on your own server: a model and the size of its vectors, each needing the other, and
both required under the lock (a lock that leaves embeddings on another provider is not a lock). An
embedding address, when given, is checked as the chat address is; empty, embeddings go to the chat
address.
*/}}
{{- define "automatos.validateOwnServerEmbedding" -}}
{{- $ownServer := ((.Values.edition.enterprise | default dict).models | default dict).ownServer | default dict -}}
{{- $embedding := $ownServer.embedding | default dict -}}
{{- $model := toString ($embedding.model | default "") | trim -}}
{{- $dimension := include "automatos.positiveWhole" $embedding.dimension -}}
{{- if and (include "automatos.ownServerDimensionSet" $embedding.dimension) (not $dimension) }}
{{- fail "edition.enterprise.models.ownServer.embedding.dimension must be a positive whole number, the size of the vectors the embedding model gives, written without quotes (OWN_MODEL_EMBEDDING_DIMENSION)" }}
{{- end }}
{{- if and $dimension (not $model) }}
{{- fail "edition.enterprise.models.ownServer.embedding.dimension needs edition.enterprise.models.ownServer.embedding.model (OWN_MODEL_EMBEDDING_DIMENSION, EMBEDDING_MODEL): name the embedding model the size is for" }}
{{- end }}
{{- if not $model }}
{{- fail "edition.enterprise.models.ownServer.embedding.model is required when edition.enterprise.models.provider is \"own_server\" (ENTERPRISE_EMBEDDING_MODEL, EMBEDDING_MODEL): a lock that leaves embeddings on another provider is not a lock" }}
{{- end }}
{{- if not $dimension }}
{{- fail "edition.enterprise.models.ownServer.embedding.model needs edition.enterprise.models.ownServer.embedding.dimension, the size of the vectors it gives (OWN_MODEL_EMBEDDING_DIMENSION): it is never guessed" }}
{{- end }}
{{- with toString ($embedding.address | default "") | trim }}
{{- include "automatos.validateOwnServerAddress" (list "edition.enterprise.models.ownServer.embedding.address" "OWN_MODEL_EMBEDDING_BASE_URL" .) }}
{{- end }}
{{- end }}

{{/*
The lock on your own model server, as the API checks it at start (PRD-285 §5.9): Amazon Bedrock's
chat lists and embedding empty, the server's address, its models, default and system among their
ids, and its embedder. `config` sets none of what the chart sets from ownServer.
*/}}
{{- define "automatos.validateOwnServerLock" -}}
{{- $models := (.Values.edition.enterprise | default dict).models | default dict -}}
{{- $chat := $models.chat | default dict -}}
{{- $ownServer := $models.ownServer | default dict -}}
{{- $config := .Values.config | default dict -}}
{{- range $key := list "OWN_MODEL_BASE_URL" "OWN_MODEL_MODELS" "OWN_MODEL_EMBEDDING_BASE_URL" "OWN_MODEL_EMBEDDING_DIMENSION" }}
{{- if hasKey $config $key }}
{{- fail (printf "config.%s cannot be set when edition.enterprise.models.provider is \"own_server\": the chart sets it from edition.enterprise.models.ownServer. Remove it from config" $key) }}
{{- end }}
{{- end }}
{{- if or (gt (len ($chat.foundationModels | default list)) 0) (gt (len ($chat.inferenceProfiles | default list)) 0) }}
{{- fail "edition.enterprise.models.chat.foundationModels and chat.inferenceProfiles must be empty when edition.enterprise.models.provider is \"own_server\": they name Amazon Bedrock models. List your server's models in edition.enterprise.models.ownServer.models" }}
{{- end }}
{{- if toString ($models.embedding | default "") | trim }}
{{- fail "edition.enterprise.models.embedding must be empty when edition.enterprise.models.provider is \"own_server\": it names an Amazon Bedrock model. Set edition.enterprise.models.ownServer.embedding.model" }}
{{- end }}
{{- $address := toString ($ownServer.address | default "") | trim -}}
{{- if not $address }}
{{- fail "edition.enterprise.models.ownServer.address is required when edition.enterprise.models.provider is \"own_server\": your own model server's address, with /v1 where the server needs it (OWN_MODEL_BASE_URL)" }}
{{- end }}
{{- include "automatos.validateOwnServerAddress" (list "edition.enterprise.models.ownServer.address" "OWN_MODEL_BASE_URL" $address) }}
{{- include "automatos.validateOwnServerModels" . }}
{{- $ids := list }}
{{- range $entry := $ownServer.models }}
{{- $ids = append $ids (toString ($entry.id | default "") | trim) }}
{{- end }}
{{- $defaultModel := toString ($models.default | default "") | trim -}}
{{- $systemModel := toString ($models.system | default "") | trim -}}
{{- if and (gt (len $ids) 1) (not $defaultModel) }}
{{- fail "edition.enterprise.models.default is required when edition.enterprise.models.ownServer.models lists more than one model (ENTERPRISE_DEFAULT_MODEL)" }}
{{- end }}
{{- if and $defaultModel (not (has $defaultModel $ids)) }}
{{- fail "edition.enterprise.models.default must be one of the ids in edition.enterprise.models.ownServer.models (ENTERPRISE_DEFAULT_MODEL)" }}
{{- end }}
{{- if and $systemModel (not (has $systemModel $ids)) }}
{{- fail "edition.enterprise.models.system must be one of the ids in edition.enterprise.models.ownServer.models (ENTERPRISE_SYSTEM_MODEL)" }}
{{- end }}
{{- include "automatos.validateOwnServerEmbedding" . }}
{{- end }}

{{/*
OWN_MODEL_MODELS: ownServer.models as one JSON list on one line, each entry {"model_id",
"context_window", "max_output_tokens"?, "supports_functions"?, "supports_vision"?}, a key left out
when its value is not given (the API's defaults then hold). Sizes are JSON numbers.
*/}}
{{- define "automatos.ownServerModelsJson" -}}
{{- $entries := list -}}
{{- range $entry := (((.Values.edition.enterprise | default dict).models | default dict).ownServer | default dict).models | default list -}}
{{- $item := dict "model_id" (toString ($entry.id | default "") | trim) "context_window" (include "automatos.positiveWhole" $entry.contextWindow | atoi) -}}
{{- with include "automatos.positiveWhole" $entry.maxOutputTokens -}}
{{- $_ := set $item "max_output_tokens" (atoi .) -}}
{{- end -}}
{{- if kindIs "bool" $entry.tools -}}
{{- $_ := set $item "supports_functions" $entry.tools -}}
{{- end -}}
{{- if kindIs "bool" $entry.vision -}}
{{- $_ := set $item "supports_vision" $entry.vision -}}
{{- end -}}
{{- $entries = append $entries $item -}}
{{- end -}}
{{- toJson $entries -}}
{{- end }}

{{/* Your own model server's settings under the own_server lock, after the checks. */}}
{{- define "automatos.ownServerEnv" -}}
{{- $ownServer := ((.Values.edition.enterprise | default dict).models | default dict).ownServer | default dict -}}
{{- $embedding := $ownServer.embedding | default dict }}
- name: OWN_MODEL_BASE_URL
  value: {{ $ownServer.address | toString | trim | quote }}
- name: OWN_MODEL_MODELS
  value: {{ include "automatos.ownServerModelsJson" . | quote }}
{{- with toString ($embedding.address | default "") | trim }}
- name: OWN_MODEL_EMBEDDING_BASE_URL
  value: {{ . | quote }}
{{- end }}
- name: OWN_MODEL_EMBEDDING_DIMENSION
  value: {{ include "automatos.positiveWhole" $embedding.dimension | quote }}
{{- end }}
