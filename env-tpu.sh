# ReCamMaster TPU env — source before any torch_xla run on this v7x VM.
#   source env-tpu.sh                       # uses ./venv-recam or ../venv-recam
#   VENV=/path/to/venv source env-tpu.sh    # or point at your venv explicitly
#
# Why: this is a TPU v7x (tpu7x-8, Ironwood). torch_xla can't parse the new
# `tpu-env` metadata key (it expects ACCELERATOR_TYPE, the VM exposes
# TPU_ACCELERATOR_TYPE), so we feed the config via env vars and set
# TPU_SKIP_MDS_QUERY=1 to bypass the metadata query entirely.
#
# Working stack (venv-recam): torch 2.9.0+cpu + torch_xla 2.10.0 nightly + libtpu 0.0.43.
# v7x needs libtpu 0.0.43; its PJRT API (0.113) needs torch_xla 2.10 (2.9 mismatches).

# Activate the torch_xla venv if not already active. Override the location with
# VENV=/path/to/venv; otherwise look next to this script, then one level up.
if [ -z "${VIRTUAL_ENV:-}" ]; then
  _here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
  VENV="${VENV:-}"
  if [ -z "$VENV" ]; then
    for _c in "$_here/venv-recam" "$_here/../venv-recam"; do
      [ -f "$_c/bin/activate" ] && VENV="$_c" && break
    done
  fi
  if [ -n "$VENV" ] && [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
  else
    echo "[env-tpu] venv not found — set VENV=/path/to/venv (torch_xla env) and re-source" >&2
  fi
fi

export PJRT_DEVICE=TPU
export TPU_SKIP_MDS_QUERY=1
export TPU_ACCELERATOR_TYPE=tpu7x-8
export TPU_HOST_BOUNDS=1,1,1
export TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
export TPU_WORKER_ID=0
# NOTE: do NOT export CLOUD_TPU_TASK_ID here. Single-process falls back to
# TPU_WORKER_ID=0. In multiprocess (xmp.spawn / Lightning --devices auto) each
# process must get a DISTINCT task id: torch_xla's configure_topology() does
# os.environ.setdefault(CLOUD_TPU_TASK_ID, worker_id*local_world_size+local_rank).
# Pinning it to 0 here makes setdefault a no-op, so all 8 procs think they are
# task 0 -> "Mismatch barrier id ... PRE_START_SESSION_BARRIER" at init. Leaving
# it unset works for both single- and multi-process (verified: 8-way all_reduce OK).
# Single-host tpu7x-8: pin the worker hostname. With TPU_SKIP_MDS_QUERY=1 libtpu
# can't auto-derive it, tries anyway, fails, and stuffs its own warning string
# ("WARNING: could not determine TPU worker hostnames...") into TPU_WORKER_HOSTNAMES
# — which a later libtpu check then rejects (INVALID_ARGUMENT). Setting it here
# avoids the whole auto-detect path. Comma-separate IPs/hostnames for multi-host.
export TPU_WORKER_HOSTNAMES=localhost

echo "[env-tpu] PJRT_DEVICE=$PJRT_DEVICE  TPU_ACCELERATOR_TYPE=$TPU_ACCELERATOR_TYPE  (venv: ${VIRTUAL_ENV##*/})"
