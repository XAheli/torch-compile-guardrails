#!/usr/bin/env bash
# Link an editable Torch build and its Triton package into the project venv.
set -euo pipefail

guardrails_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
guardrails_torch_root="${GUARDRAILS_PYTORCH_ROOT:-${guardrails_root}/../pytorch}"
guardrails_python="${guardrails_root}/.venv/bin/python"
guardrails_torch_python="${guardrails_torch_root}/.venv/bin/python"

if [[ ! -x "${guardrails_python}" || ! -x "${guardrails_torch_python}" ]]; then
  echo "Create the project venv and set GUARDRAILS_PYTORCH_ROOT to a built Torch checkout." >&2
  exit 1
fi

guardrails_site="$("${guardrails_python}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
guardrails_torch_site="$("${guardrails_torch_python}" -c 'import site; from pathlib import Path; print(next(p for p in site.getsitepackages() if (Path(p) / "_editable_skbc_torch.pth").is_file()))')"
if [[ ! -f "${guardrails_torch_site}/_editable_skbc_torch.py" ]]; then
  echo "Editable Torch hooks are missing from ${guardrails_torch_site}." >&2
  exit 1
fi

if [[ -d "${guardrails_torch_site}/triton" && -e "${guardrails_site}/triton" && ! -L "${guardrails_site}/triton" ]]; then
  echo "Remove the existing Triton installation from the project venv before linking." >&2
  exit 1
fi
shopt -s nullglob
for guardrails_metadata in "${guardrails_torch_site}"/{torch,triton}-*.dist-info; do
  guardrails_target="${guardrails_site}/$(basename "${guardrails_metadata}")"
  if [[ -e "${guardrails_target}" && ! -L "${guardrails_target}" ]]; then
    echo "Remove the existing $(basename "${guardrails_metadata}") from the project venv before linking." >&2
    exit 1
  fi
done

rm -f "${guardrails_site}/_local_pytorch.pth"
cp "${guardrails_torch_site}/_editable_skbc_torch.pth" "${guardrails_site}/"
cp "${guardrails_torch_site}/_editable_skbc_torch.py" "${guardrails_site}/"

if [[ -d "${guardrails_torch_site}/triton" ]]; then
  ln -sfn "${guardrails_torch_site}/triton" "${guardrails_site}/triton"
fi
for guardrails_metadata in "${guardrails_torch_site}"/{torch,triton}-*.dist-info; do
  ln -sfn "${guardrails_metadata}" "${guardrails_site}/$(basename "${guardrails_metadata}")"
done
echo "Linked Torch/Triton from ${guardrails_torch_site}."
