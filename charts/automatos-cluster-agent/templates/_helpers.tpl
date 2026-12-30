{{/*
Expand the name of the chart.
*/}}
{{- define "automatos-cluster-agent.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "automatos-cluster-agent.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Chart label.
*/}}
{{- define "automatos-cluster-agent.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels.
*/}}
{{- define "automatos-cluster-agent.labels" -}}
helm.sh/chart: {{ include "automatos-cluster-agent.chart" . }}
{{ include "automatos-cluster-agent.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels.
*/}}
{{- define "automatos-cluster-agent.selectorLabels" -}}
app.kubernetes.io/name: {{ include "automatos-cluster-agent.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
ServiceAccount name.
*/}}
{{- define "automatos-cluster-agent.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "automatos-cluster-agent.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Container image reference (prefers immutable @sha256: digest when provided).
*/}}
{{- define "automatos-cluster-agent.image" -}}
{{- if .Values.image.digest }}
{{- printf "%s@%s" .Values.image.repository .Values.image.digest }}
{{- else }}
{{- $tag := default .Chart.AppVersion .Values.image.tag }}
{{- printf "%s:%s" .Values.image.repository $tag }}
{{- end }}
{{- end }}

{{/*
Effective bootstrap token (supports top-level bootstrapToken and auth.bootstrapToken).
*/}}
{{- define "automatos-cluster-agent.bootstrapToken" -}}
{{- $authToken := "" -}}
{{- if .Values.auth -}}
{{- $authToken = default "" .Values.auth.bootstrapToken -}}
{{- end -}}
{{- default $authToken .Values.bootstrapToken -}}
{{- end }}

{{/*
Bootstrap Secret name.
*/}}
{{- define "automatos-cluster-agent.bootstrapSecretName" -}}
{{- if .Values.existingBootstrapSecret }}
{{- .Values.existingBootstrapSecret }}
{{- else }}
{{- printf "%s-bootstrap" (include "automatos-cluster-agent.fullname" .) }}
{{- end }}
{{- end }}

{{/*
Security guard: validate managedSecretNames never includes wildcards (* or ?),
automatos-agent-identity, or Helm release secrets (sh.helm.release.*).
*/}}
{{- define "automatos-cluster-agent.validateManagedSecrets" -}}
{{- range $secret := .Values.managedSecretNames }}
{{- $name := trim (toString $secret) }}
{{- if or (eq $name "") (contains "*" $name) (contains "?" $name) }}
{{- fail (printf "managedSecretNames must not contain empty or wildcard entries (got %q)" $name) }}
{{- end }}
{{- if eq $name "automatos-agent-identity" }}
{{- fail "managedSecretNames must not include reserved agent identity secret 'automatos-agent-identity'" }}
{{- end }}
{{- if hasPrefix "sh.helm.release." $name }}
{{- fail (printf "managedSecretNames must not include Helm release secret %q (sh.helm.release.*)" $name) }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Security guard: validate sandboxNamespace is isolated from allowedNamespaces
and from the agent's own release namespace.
*/}}
{{- define "automatos-cluster-agent.validateSandboxNamespace" -}}
{{- if .Values.sandboxNamespace }}
{{- if eq .Values.sandboxNamespace .Release.Namespace }}
{{- fail (printf "sandboxNamespace %q must not equal the agent release namespace %q" .Values.sandboxNamespace .Release.Namespace) }}
{{- end }}
{{- if has .Values.sandboxNamespace .Values.allowedNamespaces }}
{{- fail (printf "sandboxNamespace %q must be isolated from allowedNamespaces" .Values.sandboxNamespace) }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Security guard: validate controlPlaneUrl uses HTTPS unless allowInsecureHttp is set.
*/}}
{{- define "automatos-cluster-agent.validateControlPlaneUrl" -}}
{{- $url := trim (toString .Values.controlPlaneUrl) }}
{{- if not $url }}
{{- fail "controlPlaneUrl is required" }}
{{- end }}
{{- if and (not (hasPrefix "https://" $url)) (not .Values.allowInsecureHttp) }}
{{- fail (printf "controlPlaneUrl must use https:// (got %q)" $url) }}
{{- end }}
{{- end }}
