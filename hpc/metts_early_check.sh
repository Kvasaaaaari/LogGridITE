#!/bin/sh
# Early check of a running METTS array (shell + awk only; run on the kng login
# node, no Julia).  Reads <run_dir>/chains/chain_*.csv and prints, per basis,
# the bond-cap saturation rate (all steps and post-burn-in), the post-burn-in
# QN pole gate (max_qn_shift_ratio <= ETA, R-22), the count of post-burn-in
# QN-Z steps with E_rel >= ECRIT, the max per-bond linsolve discarded weight
# (METTS-A columns; n/a for old 10-column CSVs), and the largest projected
# chain walltime from the logged step times (startup not included).
#
# ECRIT = 0.4 / c_last: given a gate pass (c * (s - E_fin) <= 0.6), pole safety
# c * (s - E_min(sector)) < 1 needs E_fin - E_min(sector) < 0.4 / c, and
# E_rel = E_fin - E0 >= E_fin - E_min(sector), so E_rel < ECRIT is sufficient.
# beta = 256: c_last = 5.76 -> ECRIT = 0.069 (beta = 128: 2.88 -> 0.139).
#
# usage: QCAP=300 XCAP=200 BURN=10 ETA=0.6 ECRIT=0.069 NSTEPS=50 sh hpc/metts_early_check.sh <run_dir>
cd "$1/chains" || exit 1
awk -F, -v qcap="${QCAP:-300}" -v xcap="${XCAP:-200}" -v burn="${BURN:-10}" -v eta="${ETA:-0.6}" \
    -v ecrit="${ECRIT:-0.069}" -v nsteps="${NSTEPS:-50}" '
FNR == 1 { nch++; st[FILENAME] = 0; next }   # header-only chains count as 0 steps
NF < 10 { next }                             # partial line of a running chain
{
  st[FILENAME] = $1; t[FILENAME] += $7 + $8
  if ($6 == 1) {
    nz++; if ($4 >= qcap) zs++; bis += $9
    if (NF >= 12 && $12 != "NaN") { ntz++; if ($12 + 0 > tzmax) tzmax = $12 + 0 }
    if ($1 > burn) {
      nzp++; if ($4 >= qcap) zsp++
      if ($10 == "NaN" || $10 == "Inf" || $10 == "-Inf" || $10 + 0 > eta) viol++
      if ($10 + 0 > smax) smax = $10 + 0
      if ($3 + 0 >= ecrit) ehi++
    }
  } else {
    nx++; if ($4 >= xcap) xs++
    if (NF >= 12 && $12 != "NaN") { ntx++; if ($12 + 0 > txmax) txmax = $12 + 0 }
  }
}
END {
  smin = 1e9; for (f in st) { if (st[f] < smin) smin = st[f]; if (st[f] > smx) smx = st[f]
                              if (st[f] > 0) { p = t[f] * nsteps / st[f] / 3600; if (p > pmax) pmax = p } }
  printf "chains=%d  steps done min/max=%d/%d  projected walltime max=%.1f h (sum of step times, no startup)\n", nch, smin, smx, pmax
  printf "QN-Z: %d steps, saturated at maxdim_qn=%d: %d (%.2f%%), post-burn-in %d/%d (%.2f%%)  bisections=%d  max truncerr=%s\n", nz, qcap, zs, nz ? 100 * zs / nz : 0, zsp, nzp, nzp ? 100 * zsp / nzp : 0, bis, ntz ? sprintf("%.2e", tzmax) : "n/a"
  printf "dense-X: %d steps, saturated at maxdim=%d: %d (%.2f%%)  max truncerr=%s\n", nx, xcap, xs, nx ? 100 * xs / nx : 0, ntx ? sprintf("%.2e", txmax) : "n/a"
  printf "post-burn-in (step > %d) QN-Z: %d steps, max_qn_shift_ratio max=%.4f, gate violations (> %.2f or non-finite)=%d\n", burn, nzp, smax, eta, viol
  printf "post-burn-in QN-Z steps with E_rel >= %.3f (pole safety not implied by the gate): %d\n", ecrit, ehi
  if (viol > 0) print "ACTION: gate violation -> scancel and report"
  if (nzp && zsp / nzp > 0.10) print "REPORT: post-burn-in QN-Z saturation above 10% (do not resubmit)"
  if (ehi > 0) print "REPORT: post-burn-in QN-Z steps at E_rel >= ecrit (gate pass does not imply pole safety there)"
}' chain_*.csv
