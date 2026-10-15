//
// Heisenberg model DMRG benchmark  (spin-1/2, open boundary)
//
//   H = sum_{j=1}^{N-1} [ 0.5 S+_j S-_{j+1} + 0.5 S-_j S+_{j+1} + Sz_j Sz_{j+1} ]
//
// N defaults to 8. Mirrors test/heisenberg_dmrg.jl so the two implementations
// can be compared directly. The exact energy is computed by the Julia script
// (dense diagonalization of the 2^N x 2^N Hamiltonian).
//
// Usage:  make && ./heisenberg_dmrg [N]
//
#include "itensor/all.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace itensor;

std::tuple<Real, double, int>
run_dmrg(MPO const& H, SiteSet const& sites, std::vector<int> const& maxdims)
  {
  int N = length(sites);

  auto state = InitState(sites);
  for(int j = 1; j <= N; ++j) state.set(j, (j % 2 == 1) ? "Up" : "Dn");
  auto psi0 = MPS(state);

  auto sweeps = Sweeps((int)maxdims.size());
  for(int i = 0; i < (int)maxdims.size(); ++i) sweeps.setmaxdim(i + 1, maxdims[i]);
  sweeps.cutoff() = 1E-12;
  sweeps.noise() = 1E-6, 1E-8, 0.0;

  auto t0 = std::chrono::steady_clock::now();
  // "Silent" suppresses the per-sweep observer output (it implies Quiet too).
  auto [energy, psi] = dmrg(H, psi0, sweeps, "Silent");
  auto t1 = std::chrono::steady_clock::now();

  double secs = std::chrono::duration<double>(t1 - t0).count();
  return std::make_tuple(energy, secs, maxLinkDim(psi));
  }

int
main(int argc, char* argv[])
  {
  int N = 8;
  if(argc > 1) N = std::atoi(argv[1]);

  printf("======================================================================\n");
  printf("Heisenberg DMRG benchmark (C++ / ITensor)\n");
  printf("======================================================================\n");
  printf("sites N          = %d   (spin-1/2, open boundary, QN-conserving)\n", N);
  printf("compiler         = clang++ -std=c++17 -O2 (Accelerate BLAS)\n\n");

  auto sites = SpinHalf(N, {"ConserveQNs=", true});

  auto ampo = AutoMPO(sites);
  for(int j = 1; j < N; ++j)
    {
    ampo += 0.5, "S+", j, "S-", j + 1;
    ampo += 0.5, "S-", j, "S+", j + 1;
    ampo += 1.0, "Sz", j, "Sz", j + 1;
    }
  auto H = toMPO(ampo);

  std::vector<std::pair<std::string, std::vector<int>>> cases = {
    {"maxdim=10",  {10, 10, 10, 10, 10}},
    {"maxdim=20",  {10, 20, 20, 20, 20}},
    {"maxdim=50",  {10, 20, 50, 50, 50}},
    {"maxdim=100", {10, 20, 50, 100, 100}},
    {"converged",  {10, 20, 50, 100, 200, 200}},
  };

  printf("%-12s %-20s %-10s %-8s\n", "case", "E_DMRG", "time [s]", "maxdim");
  printf("----------------------------------------------------------------------\n");

  for(auto const& c : cases)
    {
    auto [energy, secs, maxdim] = run_dmrg(H, sites, c.second);
    printf("%-12s %-20.12f %-10.3f %-8d\n", c.first.c_str(), energy, secs, maxdim);
    }

  printf("----------------------------------------------------------------------\n");
  printf("done.\n");
  return 0;
  }
