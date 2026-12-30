#!/usr/bin/env bash
set -euo pipefail

# Refuse Python optimization flags with literal exit 2
if [[ "${PYTHONOPTIMIZE:-}" != "" && "${PYTHONOPTIMIZE:-}" != "0" ]]; then
  echo "ERROR: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is forbidden." >&2
  exit 2
fi
for arg in "$@"; do
  if [[ "$arg" == "-O" || "$arg" == "-OO" ]]; then
    echo "ERROR: Optimization flag $arg is forbidden." >&2
    exit 2
  fi
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1
export PYTHONHASHSEED=0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# Clean any stray __pycache__ / .pyc
rm -rf __pycache__ scripts/__pycache__

# Verify python3 -O refusal and PYTHONOPTIMIZE=1 refusal directly
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_2.py >/dev/null 2>&1
RC_OPT=$?
set -e
if [[ "$RC_O" -ne 2 || "$RC_OPT" -ne 2 ]]; then
  echo "ERROR: Expected exit 2 from -O ($RC_O) and PYTHONOPTIMIZE=1 ($RC_OPT)." >&2
  exit 1
fi
echo "OPT_REFUSAL OK: python3 -O -> exit $RC_O, PYTHONOPTIMIZE=1 -> exit $RC_OPT"

python3 scripts/prove_theorem_1.py
python3 scripts/prove_theorem_2.py
python3 scripts/prove_theorem_3.py
python3 scripts/prove_theorem_4.py
python3 scripts/prove_theorem_5.py
python3 scripts/audit_literature.py
python3 scripts/make_figures.py
python3 scripts/check_cpp_cross.py

if [[ "${BUILD_MANIFEST:-0}" == "1" ]]; then
  python3 scripts/build_manifest.py build
fi
python3 scripts/build_manifest.py verify
python3 scripts/tamper_tests.py
# Re-verify hygiene after tamper_report.json written (rebuild manifest if requested)
if [[ "${BUILD_MANIFEST:-0}" == "1" ]]; then
  python3 scripts/build_manifest.py build
  python3 scripts/build_manifest.py verify
fi
python3 scripts/check_md_hygiene.py
echo "VERIFY_PC1709=PASS"
