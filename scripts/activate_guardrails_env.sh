#!/usr/bin/env bash
# Source this file to activate the project's environment.

_guardrails_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
if [[ ! -x "${_guardrails_root}/.venv/bin/python" ]]; then
  echo "Create ${_guardrails_root}/.venv first; see README.md." >&2
  return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
source "${_guardrails_root}/.venv/bin/activate"

for _guardrails_ucx in "${HOME}/.local/openucx/ucx/lib" "${HOME}/.local/openucx/ucc/lib"; do
  if [[ -d "${_guardrails_ucx}" ]]; then
    export LD_LIBRARY_PATH="${_guardrails_ucx}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
done
if [[ -n "${GUARDRAILS_MIG_UUID:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GUARDRAILS_MIG_UUID}"
fi
unset _guardrails_root _guardrails_ucx

python -c 'import torch; print("torch:", torch.__version__, "CUDA:", torch.cuda.is_available())' \
  || { return 1 2>/dev/null || exit 1; }
