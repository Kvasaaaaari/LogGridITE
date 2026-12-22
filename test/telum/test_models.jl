# T2: Tier A MPOs + adapted two-site DMRG against exact diagonalization.
#
# Gate (STATUS.md R-31): |E_Telum - E_ED| <= 1e-10, plus gauge-invariant local
# observables; no cross-library state fidelity.

"""Ground vector of the block of `H` with label `lab` (and the block's indices)."""
function block_ground_vector(H, labels, lab)
    idx = findall(==(lab), labels)
    F = eigen(Symmetric(Matrix(H[idx, idx])))
    return F.vectors[:, 1], idx, F.values[1]
end

@testset "T2 models vs ED" begin
    @testset "Heisenberg L = 8, SU(2), dimer start" begin
        L = 8
        @test abs(HEIS8.E - HEIS8_E0) <= 1e-10
        Hd = dense_heisenberg(L)
        F = eigen(Symmetric(Hd))
        @test abs(HEIS8.E - F.values[1]) <= 1e-10
        @test F.values[2] - F.values[1] > 1e-3          # unique (singlet) ground state
        # dimer start energy, as a check of the product-state builder and expect_mpo
        @test expect_mpo(HEIS8.H, dimer_mps(HEIS8.H)) ≈ -0.75 * (L ÷ 2) atol = 1e-12
        @test norm2_mps(HEIS8.ψ) ≈ 1 atol = 1e-12
        # bond energies <S_j . S_j+1> from a site-dependent MPO
        v = F.vectors[:, 1]
        for j in 1:L-1
            e = zeros(L - 1); e[j] = 1.0
            Ej = expect_mpo(heisenberg_mpo_su2(L; J=e), HEIS8.ψ)
            @test abs(Ej - dot(v, dense_heisenberg(L; J=e) * v)) <= 1e-9
        end
        @test last(HEIS8.log).maxdisc <= 1e-14
    end

    @testset "Heisenberg L = 8, Telum U(1) arm, Neel start" begin
        L = 8
        H = heisenberg_mpo_u1(L)
        ψ = product_mps(H, (i, x) -> x == ((isodd(i) ? 1 : 0,),) ? 1 : nothing)
        @test expect_mpo(H, ψ) ≈ -(L - 1) / 4 atol = 1e-12     # Neel energy
        E, _ = dmrg2!(ψ, H; nsweeps=8, cutoff=1e-14)
        @test abs(E - HEIS8_E0) <= 1e-10
    end

    # U(1)_N x SU(2)_S Hubbard chains; the site charge label is n - 1.
    @testset "Hubbard L = $L, U = $U, mu = $mu" for (L, U, mu) in
            ((4, 4.0, 2.0), (4, 4.0, 0.5), (5, 2.0, 1.0), (6, 4.0, 2.0), (6, 8.0, 1.0))
        H = hubbard_mpo(L; t=1.0, U, mu)
        Hs, labels, c = sparse_hubbard(L; t=1.0, U, mu)
        Eed, lab = blocked_ground_energy(Hs, labels)
        ψ, _ = init_mps_ed(H, 4)
        E, _ = dmrg2!(ψ, H; nsweeps=10, cutoff=1e-14)
        @test abs(E - Eed) <= 1e-10
        # local density and double occupancy (SU(2) scalars, same on every member of a multiplet)
        v, idx, _ = block_ground_vector(Hs, labels, lab)
        n(m) = c[m]' * c[m]
        for i in 1:L
            e = zeros(L); e[i] = 1.0
            ni = expect_mpo(hubbard_mpo(L; t=0.0, U=0.0, mu=-e), ψ)
            di = expect_mpo(hubbard_mpo(L; t=0.0, U=e, mu=0.0), ψ)
            ni_ed = dot(v, (n(2i - 1) + n(2i))[idx, idx] * v)
            di_ed = dot(v, (n(2i - 1) * n(2i))[idx, idx] * v)
            @test abs(ni - ni_ed) <= 1e-8
            @test abs(di - di_ed) <= 1e-8
        end
    end

    # U(1)_N x U(1)_Sz arm (T4 like-for-like with ITensor): annihilators q.Fu, q.Fd, D = 6.
    @testset "Hubbard U(1) x U(1) L = $L, U = $U, mu = $mu" for (L, U, mu) in
            ((4, 4.0, 2.0), (4, 4.0, 0.5), (5, 2.0, 1.0))
        opt = FermionSOptions(1, :U1, :U1, nothing)
        H = hubbard_mpo(L; t=1.0, U, mu, opt)
        @test sum(last, H[2].spaces[3]) == 6
        Eed, _ = blocked_ground_energy(sparse_hubbard(L; t=1.0, U, mu)[1:2]...)
        ψ, _ = init_mps_ed(H, 8)
        E, _ = dmrg2!(ψ, H; nsweeps=10, cutoff=1e-14)
        @test abs(E - Eed) <= 1e-10
    end

    @testset "Hubbard L = 6 target sector N = L, S = 0 from a product state" begin
        L, U, mu = 6, 4.0, 0.0
        H = hubbard_mpo(L; t=1.0, U, mu)
        # doubly occupied / empty pattern: running label (N - i, 2S) = (1, 0), (0, 0), ...
        ψ = product_mps(H, (i, x) -> x == ((isodd(i) ? 1 : 0,), (0,)) ? 1 : nothing)
        @test only(ψ[end].spaces[3])[1] == ((0,), (0,))
        E, _ = dmrg2!(ψ, H; nsweeps=10, cutoff=1e-14)
        Hs, labels, _ = sparse_hubbard(L; t=1.0, U, mu)
        idx0 = findall(==((L, 0)), labels)
        idx1 = findall(==((L, 2)), labels)
        E0 = eigmin(Symmetric(Matrix(Hs[idx0, idx0])))
        @test eigmin(Symmetric(Matrix(Hs[idx1, idx1]))) > E0 + 1e-3   # sector ground state is a singlet
        @test abs(E - E0) <= 1e-10
    end
end
