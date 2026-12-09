#!/usr/bin/env bash
# kubectl exec credential plugin: hands kubectl a fresh gcloud access token (this dev box has no gke-gcloud-auth-plugin).
tok=$(/snap/google-cloud-cli/current/bin/gcloud auth print-access-token)
printf '{"apiVersion":"client.authentication.k8s.io/v1beta1","kind":"ExecCredential","status":{"token":"%s"}}\n' "$tok"
