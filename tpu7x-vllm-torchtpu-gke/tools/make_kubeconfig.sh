#!/usr/bin/env bash
# Write a kubeconfig for zzl-tpu-gke whose credentials come from tools/gcloud_token_cred.sh, so long waits
# (model load + compile, up to 3 h) are not cut off by the 1 h access-token expiry.
#   bash tools/make_kubeconfig.sh [out, default /tmp/kc-zzl-exec]; then export KUBECONFIG=<out>
set -euo pipefail
OUT=${1:-/tmp/kc-zzl-exec}; HERE=$(cd "$(dirname "$0")" && pwd)
G=/snap/google-cloud-cli/current/bin/gcloud
read -r EP CA < <($G container clusters describe "${CLUSTER:-zzl-tpu-gke}" --region "${REGION:-us-central1}" \
  --format='value(endpoint,masterAuth.clusterCaCertificate)')
cat > "$OUT" <<YAML
apiVersion: v1
kind: Config
clusters:
- name: zzl
  cluster: {server: "https://$EP", certificate-authority-data: "$CA"}
users:
- name: zzl
  user:
    exec:
      apiVersion: client.authentication.k8s.io/v1beta1
      command: $HERE/gcloud_token_cred.sh
      interactiveMode: Never
contexts:
- name: zzl
  context: {cluster: zzl, user: zzl}
current-context: zzl
YAML
chmod 600 "$OUT"; echo "$OUT"
