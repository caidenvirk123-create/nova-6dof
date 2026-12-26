"""
Unit tests: structural spec layer + free-free Euler-Bernoulli beam (v3.0.0, Stage 1).

Covers nova.specs.rocket_spec (structural fields, axial segments, station markers, v2.1.0
backward compatibility) and nova.structural.beam_model (FreeFreeBeam, BendingModes,
ModeSchedule).

Independent references used (nothing here validates the code against itself):
  * the closed-form free-free roots  cos(βL) cosh(βL) = 1  (βL = 4.73004, 7.85320, 10.99561)
    and the analytical mode shape  φ(x) = cosh βx + cos βx − σ (sinh βx + sin βx),
    σ = (cosh βL − cos βL)/(sinh βL − sin βL), mass-normalised by quadrature in this file
  * rigid-body mass / centroid / pitch inertia of a uniform bar: m, L/2, m L²/12
  * the exact scaling law of a uniformly loaded beam: M(f) = (1 + f m_p/m_d) M(0)  ⇒
    ω_i(f) = ω_i(0)/√(1 + f m_p/m_d)
  * Rayleigh monotonicity (adding mass never raises an eigenvalue)
  * the thin-wall tube limit I ≈ π R³ t and the solid-disc limit I = π R⁴/4
"""

import math

import numpy as np
import pytest

from nova.specs import rocket_spec as rs
from nova.specs.rocket_spec import (
    CUSTOM_DEFAULTS,
    PRESETS,
    RocketSpec,
    RocketSpecError,
    STD_G0,
    StructuralSegment,
    annulus_area,
    annulus_second_moment,
    default_wall_thickness,
)
from nova.structural.beam_model import (
    BeamModelError,
    BendingModes,
    FreeFreeBeam,
    ModeSchedule,
    StationModes,
)

EPS = np.finfo(np.float64).eps

# Roots of cos(x) cosh(x) = 1 (free-free beam), first three
BETA_L = (4.730040745, 7.853204624, 10.995607838)

# Uniform reference tube
L_REF, R_REF, T_REF, E_REF, RHO_REF = 40.0, 2.0, 0.005, 70.0e9, 2700.0
A_REF = math.pi * (R_REF ** 2 - (R_REF - T_REF) ** 2)
I_REF = 0.25 * math.pi * (R_REF ** 4 - (R_REF - T_REF) ** 4)
EI_REF = E_REF * I_REF
MU_REF = RHO_REF * A_REF

V210_EXPORT_KEYS = {"name", "dry_mass_kg", "propellant_mass_kg", "length_m", "diameter_m",
                    "max_thrust_n", "isp_s", "isp_sl_s", "cd", "max_gimbal_deg"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def omega_exact(n: int, length: float, ei: float, mu: float) -> float:
    """ω_n = (β_n L)² √(EI / (μ L⁴))  (n = 0 is the first elastic mode)."""
    return BETA_L[n] ** 2 * math.sqrt(ei / (mu * length ** 4))


def uniform_spec_dict(prop_ratio: float = 0.0, **over) -> dict:
    """Uniform tube whose dry mass is exactly the shell mass ρAL (so μ = ρA when empty)."""
    dry = RHO_REF * A_REF * L_REF
    d = {
        "name": "Uniform", "dry_mass_kg": dry, "propellant_mass_kg": prop_ratio * dry,
        "length_m": L_REF, "diameter_m": 2.0 * R_REF, "max_thrust_n": 1.0e6, "isp_s": 300.0,
        "wall_thickness_m": T_REF, "youngs_modulus_pa": E_REF, "material_density_kg_m3": RHO_REF,
    }
    d.update(over)
    return d


def uniform_spec(prop_ratio: float = 0.0, **over) -> RocketSpec:
    return RocketSpec.from_dict(uniform_spec_dict(prop_ratio, **over))


def analytic_mode(n: int, x: np.ndarray, length: float, mu: float, deriv: int = 0) -> np.ndarray:
    """Mass-normalised analytical free-free mode (tip positive), value / slope / curvature."""
    b = BETA_L[n] / length
    sig = ((math.cosh(BETA_L[n]) - math.cos(BETA_L[n]))
           / (math.sinh(BETA_L[n]) - math.sin(BETA_L[n])))

    def raw(xx, d):
        c, ch, s, sh = np.cos(b * xx), np.cosh(b * xx), np.sin(b * xx), np.sinh(b * xx)
        if d == 0:
            return ch + c - sig * (sh + s)
        if d == 1:
            return b * (sh - s - sig * (ch + c))
        return b * b * (ch - c - sig * (sh - s))

    xg = np.linspace(0.0, length, 20001)
    f2 = raw(xg, 0) ** 2
    norm = 1.0 / math.sqrt(mu * float(np.sum(0.5 * (f2[1:] + f2[:-1]) * np.diff(xg))))
    sign = 1.0 if raw(np.array(length), 0) > 0.0 else -1.0
    return sign * norm * raw(np.asarray(x, dtype=float), deriv)


def rigid_vectors(beam: FreeFreeBeam):
    """Nodal vectors of rigid translation and rigid pitch (w = x, theta = 1)."""
    n = beam.x_nodes_m.size
    t = np.zeros(2 * n)
    t[0::2] = 1.0
    r = np.zeros(2 * n)
    r[0::2] = beam.x_nodes_m
    r[1::2] = 1.0
    return t, r


def rocket_beam(n_el: int = 60, **kw) -> FreeFreeBeam:
    return FreeFreeBeam.from_spec(RocketSpec.from_parts(**kw), n_el)


@pytest.fixture
def rng():
    return np.random.default_rng(20261207)


# ---------------------------------------------------------------------------
# backward compatibility (v2.1.0)
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:
    def test_v210_presets_unchanged(self):
        s = PRESETS["lunar"]
        assert (s.dry_mass_kg, s.propellant_mass_kg, s.length_m, s.diameter_m) == (
            90_000.0, 360_000.0, 60.0, 5.0)
        assert s.wet_mass_kg == 450_000.0
        assert s.isp_sl_s == 310.0
        assert s.ref_area_m2 == pytest.approx(math.pi * 2.5 ** 2, rel=1e-15)
        assert s.thrust_to_weight == pytest.approx(3500e3 / (450_000.0 * STD_G0), rel=1e-15)
        assert s.delta_v_m_s == pytest.approx(380.0 * STD_G0 * math.log(5.0), rel=1e-15)
        assert s.inertia_diag_kgm2[1] == pytest.approx(450_000.0 * (3 * 2.5 ** 2 + 60.0 ** 2) / 12.0,
                                                       rel=1e-15)
        assert not s.is_launchable                      # TWR 0.79 at 1 g (v2.1.0 behaviour)
        assert PRESETS["inner"].is_launchable           # TWR 1.08

    def test_new_fields_default_cleanly(self):
        s = PRESETS["inner"]
        assert s.wall_thickness_m is None and s.structure_segments is None
        assert s.youngs_modulus_pa == rs.DEFAULT_YOUNGS_MODULUS_PA
        assert s.material_density_kg_m3 == rs.DEFAULT_MATERIAL_DENSITY_KG_M3
        assert 0.01 <= s.modal_damping_ratio <= 0.02
        assert (s.x_imu_norm, s.x_nozzle_norm) == (rs.DEFAULT_X_IMU_NORM, rs.DEFAULT_X_NOZZLE_NORM)

    def test_positional_construction_still_works(self):
        s = RocketSpec("Lunar", 90_000.0, 360_000.0, 60.0, 5.0, 3500e3, 380.0, isp_sl_s=310.0)
        assert s == PRESETS["lunar"]

    def test_from_parts_unchanged(self):
        s = RocketSpec.from_parts()
        assert s.dry_mass_kg == 2_200.0 + 18_000.0 + 5_200.0
        assert s.propellant_mass_kg == 360_000.0
        assert s.length_m == 11.0 + 42.0 + 4.5
        assert s.diameter_m == 5.2
        assert s.max_thrust_n == 7_600_000.0
        assert s.isp_s == pytest.approx(312.0, rel=1e-15)
        # same totals as the manual-entry form defaults
        assert s.dry_mass_kg == float(CUSTOM_DEFAULTS["dry_mass_kg"])
        assert s.length_m == float(CUSTOM_DEFAULTS["length_m"])

    @pytest.mark.parametrize("spec", [PRESETS["lunar"], PRESETS["outer"], RocketSpec.from_parts(),
                                      RocketSpec.from_parts("Crew Capsule", "Heavy Lift Tank",
                                                            "Heavy Booster Cluster",
                                                            "2x Solid Strap-On Boosters",
                                                            "Grid Fins", visual_style="nasa")])
    def test_export_has_no_structural_keys_by_default(self, spec):
        assert not (set(spec._export_dict()) & (set(rs._STRUCTURAL_KEYS) | {"structure_segments"}))
        if spec.nose_part is None:
            assert set(spec._export_dict()) == V210_EXPORT_KEYS

    def test_v210_json_loads_and_roundtrips_byte_identical(self, tmp_path):
        d = {"name": "Legacy", "dry_mass_kg": 25400.0, "propellant_mass_kg": 360000.0,
             "length_m": 57.5, "diameter_m": 5.2, "max_thrust_n": 7600000.0, "isp_s": 312.0}
        p1 = tmp_path / "legacy.json"
        p1.write_text(__import__("json").dumps(d), encoding="utf-8")
        spec = RocketSpec.from_file(p1)
        assert spec == RocketSpec.from_dict(d)
        out1 = spec.to_json(tmp_path / "a.json").read_bytes()
        out2 = RocketSpec.from_file(tmp_path / "a.json").to_json(tmp_path / "b.json").read_bytes()
        assert out1 == out2
        assert set(__import__("json").loads(out1)) == V210_EXPORT_KEYS

    @pytest.mark.skipif(rs.tomllib is None, reason="no TOML reader available")
    def test_v210_toml_roundtrip_unchanged(self, tmp_path):
        spec = RocketSpec.from_parts(name="Toml", booster_part="2x Liquid Side Boosters")
        back = RocketSpec.from_file(spec.to_toml(tmp_path / "s.toml"))
        assert back == spec
        assert "[[" not in (tmp_path / "s.toml").read_text(encoding="utf-8")

    def test_unknown_part_names_still_load_and_fall_back_to_one_tube(self):
        """v2.1.0 never validated part names at load time; that must not change."""
        d = {"name": "X", "dry_mass_kg": 1e4, "propellant_mass_kg": 1e5, "length_m": 30.0,
             "diameter_m": 3.0, "max_thrust_n": 2e6, "isp_s": 300.0,
             "nose_part": "Mystery Nose", "tank_part": "Medium Orbital Tank"}
        s = RocketSpec.from_dict(d)
        assert len(s.axial_segments()) == 1

    def test_unknown_and_missing_fields_still_rejected(self):
        with pytest.raises(RocketSpecError, match="unknown field"):
            RocketSpec.from_dict({**uniform_spec_dict(), "bogus": 1})
        d = uniform_spec_dict()
        d.pop("isp_s")
        with pytest.raises(RocketSpecError, match="missing required"):
            RocketSpec.from_dict(d)


# ---------------------------------------------------------------------------
# structural spec layer
# ---------------------------------------------------------------------------

class TestCrossSection:
    @pytest.mark.parametrize("ratio", [1e-4, 1e-3, 1e-2])
    def test_thin_wall_limit(self, ratio):
        r, t = 2.0, 2.0 * ratio
        assert annulus_second_moment(r, t) == pytest.approx(math.pi * r ** 3 * t, rel=1.5 * ratio + 1e-12)
        assert annulus_area(r, t) == pytest.approx(2.0 * math.pi * r * t, rel=ratio + 1e-12)

    def test_exact_annulus(self):
        assert annulus_area(R_REF, T_REF) == pytest.approx(A_REF, rel=EPS * 8)
        assert annulus_second_moment(R_REF, T_REF) == pytest.approx(I_REF, rel=EPS * 8)

    @pytest.mark.parametrize("t", [2.0, 2.0 + 1e-9, 10.0])     # t >= R -> solid disc
    def test_solid_and_degenerate_walls(self, t):
        assert annulus_second_moment(2.0, t) == pytest.approx(math.pi * 2.0 ** 4 / 4.0, rel=EPS * 8)
        assert annulus_area(2.0, t) == pytest.approx(math.pi * 4.0, rel=EPS * 8)

    def test_default_wall_thickness_hits_requested_shell_fraction(self, rng):
        for _ in range(50):
            r, ell = rng.uniform(0.5, 5.0), rng.uniform(5.0, 80.0)
            dry = rng.uniform(1e3, 1e5)
            t = default_wall_thickness(r, ell, dry, 2700.0, 0.6)
            if t < r:
                assert 2700.0 * annulus_area(r, t) * ell == pytest.approx(0.6 * dry, rel=1e-12)
            else:
                assert t == r

    def test_default_wall_is_stable_for_very_thin_shells(self):
        t = default_wall_thickness(2.0, 40.0, 5.0, 2700.0, 0.6)       # ~ 1e-5 m
        assert 0.0 < t < 1e-4
        assert 2700.0 * annulus_area(2.0, t) * 40.0 == pytest.approx(3.0, rel=1e-9)


class TestStructuralSpec:
    def test_uniform_spec_segment_properties(self):
        s = uniform_spec()
        (seg,) = s.axial_segments()
        assert isinstance(seg, StructuralSegment)
        assert (seg.length_m, seg.outer_radius_m, seg.wall_thickness_m) == (L_REF, R_REF, T_REF)
        assert seg.area_m2 == pytest.approx(A_REF, rel=1e-14)
        assert seg.second_moment_m4 == pytest.approx(I_REF, rel=1e-14)
        assert seg.ei_n_m2 == pytest.approx(EI_REF, rel=1e-14)
        assert seg.shell_mu_kg_m == pytest.approx(MU_REF, rel=1e-14)         # μ = ρ A
        assert seg.mu_dry_kg_m == pytest.approx(MU_REF, rel=1e-14)           # shell is all the dry mass
        assert s.ei_at(0.0) == s.ei_at(L_REF) == pytest.approx(EI_REF, rel=1e-14)
        assert s.mu_at(12.3, 0.0) == pytest.approx(MU_REF, rel=1e-14)

    def test_default_station_markers(self):
        s = RocketSpec.from_parts()
        assert s.x_imu_m == pytest.approx(0.8 * s.length_m, rel=1e-15)
        assert s.x_nozzle_m == 0.0
        s2 = RocketSpec.from_dict(uniform_spec_dict(x_imu_norm=0.25, x_nozzle_norm=0.02))
        assert s2.x_imu_m == pytest.approx(10.0, rel=1e-15)
        assert s2.x_nozzle_m == pytest.approx(0.8, rel=1e-15)

    def test_derived_default_wall_uses_mass_budget(self):
        s = RocketSpec.from_dict({**uniform_spec_dict(), "dry_mass_kg": 20_000.0})
        s = RocketSpec.from_dict({k: v for k, v in s._export_dict().items()
                                  if k != "wall_thickness_m"})
        (seg,) = s.axial_segments()
        assert seg.shell_mass_kg == pytest.approx(0.6 * 20_000.0, rel=1e-12)

    def test_catalog_stack_reconciles_with_spec_totals(self):
        s = RocketSpec.from_parts("Payload Fairing", "Medium Orbital Tank", "Medium Kerolox Lifter",
                                  "2x Liquid Side Boosters", "Grid Fins")
        segs, edges = s.axial_segments(), s.segment_edges_m()
        assert sum(g.length_m for g in segs) == pytest.approx(s.length_m, rel=1e-12)
        assert sum(g.dry_mass_kg for g in segs) == pytest.approx(s.dry_mass_kg, rel=1e-12)
        assert sum(g.propellant_mass_kg for g in segs) == pytest.approx(s.propellant_mass_kg, rel=1e-12)
        assert edges[0] == 0.0 and edges[-1] == s.length_m and np.all(np.diff(edges) > 0.0)
        assert len(edges) == len(segs) + 1
        assert [g.name for g in segs][0] == "Medium Kerolox Lifter"          # aft first
        assert [g.name for g in segs][-1] == "Payload Fairing"               # nose last

    def test_strap_ons_add_mass_but_no_stiffness(self):
        bare = RocketSpec.from_parts()
        boosted = RocketSpec.from_parts(booster_part="2x Liquid Side Boosters")
        assert boosted.ei_at(10.0) == pytest.approx(bare.ei_at(10.0), rel=1e-12)
        assert boosted.mu_at(10.0, 1.0) > bare.mu_at(10.0, 1.0)
        # above the booster top (44 m) the two vehicles are identical
        assert boosted.mu_at(50.0, 1.0) == pytest.approx(bare.mu_at(50.0, 1.0), rel=1e-12)

    def test_segment_at_is_right_continuous_and_bounded(self):
        s = RocketSpec.from_parts()
        edges = s.segment_edges_m()
        assert s.segment_at(0.0).name == "Medium Kerolox Lifter"
        assert s.segment_at(edges[1] - 1e-9).name == "Medium Kerolox Lifter"
        assert s.segment_at(edges[1]).name == "Medium Orbital Tank"
        assert s.segment_at(s.length_m).name == "Payload Fairing"
        with pytest.raises(RocketSpecError):
            s.segment_at(s.length_m * 1.001)
        with pytest.raises(RocketSpecError):
            s.segment_at(-1.0)

    def test_modified_totals_fall_back_to_one_tube(self):
        import dataclasses
        s = dataclasses.replace(RocketSpec.from_parts(), dry_mass_kg=30_000.0)
        assert len(s.axial_segments()) == 1
        assert s.axial_segments()[0].dry_mass_kg == 30_000.0

    def test_from_parts_structural_passthrough(self):
        s = RocketSpec.from_parts(structural={"modal_damping_ratio": 0.02, "x_imu_norm": 0.5})
        assert (s.modal_damping_ratio, s.x_imu_norm) == (0.02, 0.5)
        with pytest.raises(RocketSpecError, match="unknown structural"):
            RocketSpec.from_parts(structural={"nope": 1.0})

    @pytest.mark.parametrize("bad", [
        {"modal_damping_ratio": 1.0}, {"modal_damping_ratio": -0.01},
        {"modal_damping_ratio": float("nan")}, {"youngs_modulus_pa": 0.0},
        {"material_density_kg_m3": -1.0}, {"wall_thickness_m": 0.0}, {"wall_thickness_m": True},
        {"x_imu_norm": 1.5}, {"x_nozzle_norm": -0.1}, {"x_imu_norm": float("inf")},
    ])
    def test_rejects_bad_structural_values(self, bad):
        with pytest.raises(RocketSpecError):
            RocketSpec.from_dict(uniform_spec_dict(**bad))

    def test_rejects_shell_heavier_than_dry_mass(self):
        with pytest.raises(RocketSpecError, match="shell mass"):
            RocketSpec.from_dict(uniform_spec_dict(wall_thickness_m=2 * T_REF))


class TestExplicitSegments:
    def two_segment_dict(self):
        dry = 3.0e4
        return uniform_spec_dict(
            dry_mass_kg=dry, propellant_mass_kg=1.0e5, wall_thickness_m=None,
            structure_segments=[
                {"name": "aft", "length_m": 15.0, "outer_radius_m": 2.0, "dry_mass_kg": 2.0e4,
                 "propellant_mass_kg": 1.0e5, "wall_thickness_m": 0.008},
                {"name": "fore", "length_m": 25.0, "outer_radius_m": 1.5, "dry_mass_kg": 1.0e4,
                 "youngs_modulus_pa": 76.0e9}])

    def test_dicts_are_resolved_to_segments_with_spec_defaults(self):
        s = RocketSpec.from_dict(self.two_segment_dict())
        aft, fore = s.axial_segments()
        assert aft.wall_thickness_m == 0.008 and aft.youngs_modulus_pa == E_REF
        assert fore.youngs_modulus_pa == 76.0e9
        assert fore.shell_mass_kg == pytest.approx(0.6 * 1.0e4, rel=1e-12)    # derived wall
        assert s.segment_edges_m() == (0.0, 15.0, 40.0)

    def test_json_roundtrip(self, tmp_path):
        s = RocketSpec.from_dict(self.two_segment_dict())
        back = RocketSpec.from_file(s.to_json(tmp_path / "s.json"))
        assert back == s

    @pytest.mark.skipif(rs.tomllib is None, reason="no TOML reader available")
    def test_toml_roundtrip_with_array_of_tables(self, tmp_path):
        s = RocketSpec.from_dict(self.two_segment_dict())
        p = s.to_toml(tmp_path / "s.toml")
        assert p.read_text(encoding="utf-8").count("[[structure_segments]]") == 2
        assert RocketSpec.from_file(p) == s

    @pytest.mark.parametrize("mutate, match", [
        (lambda d: d["structure_segments"][0].update(length_m=16.0), "total length"),
        (lambda d: d["structure_segments"][1].update(dry_mass_kg=2.0e4), "total dry mass"),
        (lambda d: d["structure_segments"][0].update(propellant_mass_kg=0.0), "propellant mass"),
        (lambda d: d["structure_segments"][0].update(bogus=1.0), "unknown field"),
        (lambda d: d["structure_segments"][1].pop("outer_radius_m"), "missing required"),
        (lambda d: d["structure_segments"][0].update(wall_thickness_m=0.5), "shell mass"),
        (lambda d: d.update(structure_segments=[]), "at least one"),
        (lambda d: d.update(structure_segments="nope"), "list of segment"),
    ])
    def test_rejects_inconsistent_layouts(self, mutate, match):
        d = self.two_segment_dict()
        mutate(d)
        with pytest.raises(RocketSpecError, match=match):
            RocketSpec.from_dict(d)


# ---------------------------------------------------------------------------
# FreeFreeBeam: assembly
# ---------------------------------------------------------------------------

class TestAssembly:
    @pytest.mark.parametrize("beam", [FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 12),
                                      rocket_beam(40, booster_part="2x Solid Strap-On Boosters")])
    def test_k_and_m_symmetric_and_m_spd(self, beam):
        K, M = beam.assemble(1.0)
        assert K.shape == M.shape == (beam.n_dof, beam.n_dof)
        np.testing.assert_array_equal(K, K.T)
        np.testing.assert_allclose(M, M.T, atol=0.0, rtol=0.0)
        assert np.all(np.linalg.eigvalsh(M) > 0.0)

    @pytest.mark.parametrize("beam", [FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 12),
                                      rocket_beam(40, booster_part="2x Solid Strap-On Boosters")])
    def test_free_free_null_space_is_translation_and_pitch(self, beam):
        """No boundary conditions: K t = K r = 0 for rigid translation / pitch."""
        K, _ = beam.assemble(1.0)
        t, r = rigid_vectors(beam)
        scale = np.max(np.abs(K)) * np.max(np.abs(r))
        assert np.max(np.abs(K @ t)) <= 1e-12 * scale
        assert np.max(np.abs(K @ r)) <= 1e-12 * scale
        assert np.linalg.matrix_rank(K, tol=1e-9 * np.max(np.abs(K))) == beam.n_dof - 2

    def test_consistent_mass_matrix_reproduces_rigid_body_properties(self):
        """Uniform bar: m = μL, x_cg = L/2, I_cg = m L²/12 (exact for a consistent M)."""
        beam = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 10)
        _, M = beam.assemble(0.0)
        t, r = rigid_vectors(beam)
        m = t @ M @ t
        x_cg = (t @ M @ r) / m
        rc = r - x_cg * t
        i_cg = rc @ M @ rc
        assert m == pytest.approx(MU_REF * L_REF, rel=1e-13)
        assert x_cg == pytest.approx(L_REF / 2.0, rel=1e-13)
        assert i_cg == pytest.approx(m * L_REF ** 2 / 12.0, rel=1e-12)
        assert beam.rigid_body_properties(0.0) == pytest.approx((m, x_cg, i_cg), rel=1e-12)

    def test_rigid_body_properties_of_nonuniform_beam_match_mass_matrix(self):
        beam = rocket_beam(45, booster_part="2x Liquid Side Boosters")
        for f in (0.0, 0.4, 1.0):
            _, M = beam.assemble(f)
            t, r = rigid_vectors(beam)
            m = t @ M @ t
            x_cg = (t @ M @ r) / m
            i_cg = (r - x_cg * t) @ M @ (r - x_cg * t)
            assert beam.rigid_body_properties(f) == pytest.approx((m, x_cg, i_cg), rel=1e-11)

    @pytest.mark.parametrize("f", [-0.1, 1.5, float("nan")])
    def test_rejects_bad_prop_fraction(self, f):
        with pytest.raises(BeamModelError):
            FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 4).assemble(f)


# ---------------------------------------------------------------------------
# FreeFreeBeam: natural frequencies and mode shapes
# ---------------------------------------------------------------------------

class TestUniformFrequencies:
    def test_reference_roots_satisfy_characteristic_equation(self):
        for x in BETA_L:                       # residual scaled by the slope ~ cosh(x) at the root
            assert abs(math.cos(x) * math.cosh(x) - 1.0) / math.cosh(x) < 1e-8

    @pytest.mark.parametrize("n_el", [10, 20, 40])
    def test_matches_euler_bernoulli_within_half_percent(self, n_el):
        """Roadmap check: ω_n = (β_n L)² √(EI/(μ L⁴)), < 0.5 % for modes 1-2."""
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, n_el).solve(3)
        for n in range(2):
            ex = omega_exact(n, L_REF, EI_REF, MU_REF)
            assert abs(modes.omega_rad_s[n] / ex - 1.0) < 5e-3

    def test_converges_from_above_at_expected_rate(self):
        """Conforming Hermite FE + consistent M are Rayleigh-Ritz: ω_h >= ω, error ~ h⁴."""
        errs = []
        for n_el in (8, 16, 32):
            w = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, n_el).solve(1).omega_rad_s[0]
            ex = omega_exact(0, L_REF, EI_REF, MU_REF)
            assert w >= ex * (1.0 - 1e-12)
            errs.append(w / ex - 1.0)
        assert errs[0] > errs[1] > errs[2] > 0.0
        assert errs[0] / errs[1] > 12.0 and errs[1] / errs[2] > 12.0       # ~16 for O(h⁴)

    def test_n40_is_accurate_to_micro_level_for_three_modes(self):
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 40).solve(3)
        for n in range(3):
            ex = omega_exact(n, L_REF, EI_REF, MU_REF)
            assert modes.omega_rad_s[n] == pytest.approx(ex, rel=1e-5)

    def test_scaling_law_in_ei_mu_and_length(self, rng):
        base = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 16).solve(2).omega_rad_s
        for _ in range(10):
            a, b, c = rng.uniform(0.2, 5.0, size=3)
            w = FreeFreeBeam.uniform(c * L_REF, a * EI_REF, b * MU_REF, 16).solve(2).omega_rad_s
            np.testing.assert_allclose(w, base * math.sqrt(a / b) / c ** 2, rtol=1e-9)


class TestElasticModes:
    @pytest.mark.parametrize("beam", [FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 30),
                                      rocket_beam(60, booster_part="2x Liquid Side Boosters")])
    def test_rigid_modes_dropped_and_frequencies_positive_ascending(self, beam):
        modes = beam.solve(3)
        assert isinstance(modes, BendingModes) and modes.n_modes == 3
        assert np.all(modes.omega_rad_s > 0.0)
        assert np.all(np.diff(modes.omega_rad_s) > 0.0)
        # the lowest kept mode is a genuine bending mode, far from the ~0 rigid pair
        K, M = beam.assemble(1.0)
        w, V = np.linalg.eigh(M)                               # independent of the Cholesky route
        m_isqrt = (V / np.sqrt(w)) @ V.T
        lam_all = np.linalg.eigvalsh(m_isqrt @ K @ m_isqrt)
        assert lam_all[1] < 1e-6 * lam_all[2]
        assert modes.omega_rad_s[0] ** 2 == pytest.approx(lam_all[2], rel=1e-6)

    @pytest.mark.parametrize("n_el, expect", [(1, 2), (2, 4), (3, 6)])
    def test_mode_count_is_clamped_for_coarse_meshes(self, n_el, expect):
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, n_el).solve(10)
        assert modes.n_modes == expect
        assert modes.phi.shape == (2 * (n_el + 1), expect)
        assert np.all(modes.omega_rad_s > 0.0)

    @pytest.mark.parametrize("beam", [FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 30),
                                      rocket_beam(60), rocket_beam(60, booster_part="2x Solid Strap-On Boosters")])
    def test_mass_orthonormal_and_stiffness_diagonal(self, beam):
        """Roadmap check: φᵢᵀ M φⱼ = δᵢⱼ (unit modal mass); φᵀ K φ = diag(ω²)."""
        modes = beam.solve(3)
        K, M = beam.assemble(1.0)
        np.testing.assert_allclose(modes.phi.T @ M @ modes.phi, np.eye(3), atol=1e-10)
        # K entries span many decades on a stepped airframe: bound by the largest modal stiffness
        np.testing.assert_allclose(modes.phi.T @ K @ modes.phi, np.diag(modes.omega_rad_s ** 2),
                                   rtol=1e-6, atol=1e-8 * modes.omega_rad_s[-1] ** 2)

    def test_elastic_modes_are_m_orthogonal_to_rigid_body_motion(self):
        """No linear / angular momentum in a free-free bending mode."""
        beam = rocket_beam(60, booster_part="2x Liquid Side Boosters")
        modes = beam.solve(3)
        _, M = beam.assemble(1.0)
        t, r = rigid_vectors(beam)
        scale = math.sqrt(beam.total_mass_kg(1.0))
        np.testing.assert_allclose(t @ M @ modes.phi, 0.0, atol=1e-6 * scale)
        np.testing.assert_allclose(r @ M @ modes.phi, 0.0,
                                   atol=1e-6 * scale * beam.length_m)

    def test_sign_convention_tip_deflection_positive_and_deterministic(self):
        beam = rocket_beam(60)
        a, b = beam.solve(3), beam.solve(3)
        np.testing.assert_array_equal(a.phi, b.phi)
        np.testing.assert_array_equal(a.omega_rad_s, b.omega_rad_s)
        assert np.all(a.phi[beam.n_dof - 2, :] > 0.0)

    def test_modes_match_analytical_shapes_slopes_curvatures(self):
        beam = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 80)
        modes = beam.solve(3)
        x = np.linspace(0.0, L_REF, 161)
        for n in range(3):
            for deriv, rtol in ((0, 2e-4), (1, 5e-4), (2, 5e-3)):
                ref = analytic_mode(n, x, L_REF, MU_REF, deriv)
                got = modes.evaluate(x, deriv)[:, n]
                assert np.max(np.abs(got - ref)) <= rtol * np.max(np.abs(ref))

    def test_free_end_boundary_conditions(self):
        """Free ends: bending moment w'' and shear w''' vanish -> w'' -> 0 at both tips."""
        beam = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 80)
        modes = beam.solve(3)
        wmax = np.max(np.abs(modes.curvature(np.linspace(0.0, L_REF, 801))), axis=0)
        for x_end in (0.0, L_REF):
            assert np.all(np.abs(modes.curvature(x_end)) < 5e-3 * wmax)

    def test_uniform_beam_mode_symmetry(self):
        """Mode 1 symmetric about midspan, mode 2 antisymmetric (even-N mesh is symmetric)."""
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 40).solve(3)
        xa, xb = 0.23 * L_REF, 0.77 * L_REF
        pa, pb = modes.shape(xa), modes.shape(xb)
        atol = 1e-9 * np.max(np.abs(modes.phi[0::2, :]))
        np.testing.assert_allclose(pa[[0, 2]], pb[[0, 2]], atol=atol)
        np.testing.assert_allclose(pa[1], -pb[1], atol=atol)

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True])
    def test_rejects_bad_mode_count(self, bad):
        with pytest.raises(BeamModelError):
            FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 8).solve(bad)


class TestHermiteEvaluation:
    def test_values_at_nodes_are_the_nodal_dofs(self):
        beam = rocket_beam(40)
        modes = beam.solve(3)
        np.testing.assert_allclose(modes.shape(beam.x_nodes_m), modes.phi[0::2, :], atol=1e-15)
        np.testing.assert_allclose(modes.slope(beam.x_nodes_m), modes.phi[1::2, :], atol=1e-15)

    def test_value_and_slope_are_continuous_across_interior_nodes(self):
        beam = rocket_beam(40)
        modes = beam.solve(3)
        for xn in beam.x_nodes_m[1:-1:5]:
            d = 1e-9 * beam.length_m
            np.testing.assert_allclose(modes.shape(xn - d), modes.shape(xn + d), atol=1e-8 * np.max(np.abs(modes.phi)))
            np.testing.assert_allclose(modes.slope(xn - d), modes.slope(xn + d),
                                       atol=1e-7 * np.max(np.abs(modes.phi[1::2])))

    def test_slope_and_curvature_are_derivatives_of_the_interpolant(self):
        beam = rocket_beam(40)
        modes = beam.solve(3)
        d = 1e-5
        for x in (3.3, 17.77, 31.1, 52.9):       # chosen away from nodes
            fd1 = (modes.shape(x + d) - modes.shape(x - d)) / (2 * d)
            fd2 = (modes.slope(x + d) - modes.slope(x - d)) / (2 * d)
            np.testing.assert_allclose(fd1, modes.slope(x), rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(fd2, modes.curvature(x), rtol=1e-5, atol=1e-10)

    def test_scalar_and_array_shapes(self):
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 8).solve(3)
        assert modes.shape(1.0).shape == (3,)
        assert modes.shape(np.array([1.0, 2.0])).shape == (2, 3)

    @pytest.mark.parametrize("bad", [-1.0, L_REF * 1.01, float("nan"), float("inf")])
    def test_rejects_stations_outside_the_beam(self, bad):
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 8).solve(2)
        with pytest.raises(BeamModelError):
            modes.shape(bad)

    def test_rejects_bad_derivative_order(self):
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 8).solve(2)
        with pytest.raises(BeamModelError):
            modes.evaluate(1.0, 3)


# ---------------------------------------------------------------------------
# construction / meshing from a RocketSpec
# ---------------------------------------------------------------------------

class TestMeshing:
    def test_elements_carry_exact_segment_properties(self):
        spec = RocketSpec.from_parts("Crew Capsule", "Light Sounding Tank", "High-Isp Vacuum Engine",
                                     "2x Solid Strap-On Boosters", "Delta Fins")
        beam = FreeFreeBeam.from_spec(spec, 50)
        mid = 0.5 * (beam.x_nodes_m[:-1] + beam.x_nodes_m[1:])
        for e, x in enumerate(mid):
            assert beam.ei_n_m2[e] == spec.ei_at(x)
            assert beam.mu_dry_kg_m[e] + beam.mu_prop_kg_m[e] == pytest.approx(spec.mu_at(x, 1.0), rel=1e-14)
            assert beam.mu_dry_kg_m[e] == pytest.approx(spec.mu_at(x, 0.0), rel=1e-14)

    def test_nodes_sit_on_every_segment_boundary(self):
        spec = RocketSpec.from_parts(booster_part="2x Liquid Side Boosters")
        beam = FreeFreeBeam.from_spec(spec, 30)
        for edge in spec.segment_edges_m():
            assert np.min(np.abs(beam.x_nodes_m - edge)) < 1e-12 * spec.length_m
        assert beam.x_nodes_m[0] == 0.0 and beam.x_nodes_m[-1] == spec.length_m

    @pytest.mark.parametrize("n_req", [1, 4, 60, 200])
    def test_element_budget(self, n_req):
        spec = RocketSpec.from_parts(booster_part="2x Liquid Side Boosters")
        n_seg = len(spec.axial_segments())
        assert FreeFreeBeam.from_spec(spec, n_req).n_elements == max(n_req, n_seg)

    def test_beam_mass_equals_6dof_mass(self):
        """The beam must carry exactly the mass the point-mass simulation integrates."""
        for spec in (RocketSpec.from_parts(), RocketSpec.from_parts(booster_part="2x Solid Strap-On Boosters"),
                     PRESETS["outer"], uniform_spec(prop_ratio=2.0)):
            beam = FreeFreeBeam.from_spec(spec, 40)
            assert beam.total_mass_kg(0.0) == pytest.approx(spec.dry_mass_kg, rel=1e-12)
            assert beam.total_mass_kg(1.0) == pytest.approx(spec.wet_mass_kg, rel=1e-12)

    def test_spec_metadata_is_carried_over(self):
        spec = RocketSpec.from_dict(uniform_spec_dict(modal_damping_ratio=0.02, x_imu_norm=0.4))
        beam = FreeFreeBeam.from_spec(spec, 20)
        assert beam.damping_ratio == 0.02
        assert beam.x_imu_m == pytest.approx(0.4 * L_REF, rel=1e-15) and beam.x_nozzle_m == 0.0

    def test_spec_beam_frequencies_equal_uniform_beam(self):
        """A single-tube RocketSpec (μ = ρA, EI from the annulus) hits the analytical values."""
        modes = FreeFreeBeam.from_spec(uniform_spec(), 40).solve(3)
        for n in range(3):
            assert modes.omega_rad_s[n] == pytest.approx(omega_exact(n, L_REF, EI_REF, MU_REF), rel=1e-5)

    @pytest.mark.parametrize("kwargs", [
        dict(x_nodes_m=[0.0, 1.0, 1.0], ei_n_m2=[1.0, 1.0], mu_dry_kg_m=[1.0, 1.0]),    # repeated node
        dict(x_nodes_m=[0.0], ei_n_m2=[], mu_dry_kg_m=[]),                              # no element
        dict(x_nodes_m=[0.0, 1.0], ei_n_m2=[0.0], mu_dry_kg_m=[1.0]),                   # EI = 0
        dict(x_nodes_m=[0.0, 1.0], ei_n_m2=[1.0], mu_dry_kg_m=[-1.0]),                  # mu < 0
        dict(x_nodes_m=[0.0, 1.0], ei_n_m2=[1.0, 1.0], mu_dry_kg_m=[1.0]),              # shape
        dict(x_nodes_m=[0.0, 1.0], ei_n_m2=[1.0], mu_dry_kg_m=[1.0], mu_prop_kg_m=[-1.0]),
        dict(x_nodes_m=[0.0, 1.0], ei_n_m2=[1.0], mu_dry_kg_m=[1.0], x_imu_m=2.0),
        dict(x_nodes_m=[0.0, 1.0], ei_n_m2=[1.0], mu_dry_kg_m=[1.0], damping_ratio=1.0),
        dict(x_nodes_m=[0.0, float("nan")], ei_n_m2=[1.0], mu_dry_kg_m=[1.0]),
    ])
    def test_rejects_invalid_definitions(self, kwargs):
        with pytest.raises(BeamModelError):
            FreeFreeBeam(**kwargs)


# ---------------------------------------------------------------------------
# stations: x_IMU / x_nozzle
# ---------------------------------------------------------------------------

class TestStations:
    def test_station_values_equal_direct_evaluation(self):
        spec = RocketSpec.from_parts(structural={"x_imu_norm": 0.62, "x_nozzle_norm": 0.01})
        beam = FreeFreeBeam.from_spec(spec, 60)
        modes = beam.solve(3)
        st = modes.at_stations()
        assert isinstance(st, StationModes)
        np.testing.assert_array_equal(st.phi_imu, modes.shape(spec.x_imu_m))
        np.testing.assert_array_equal(st.dphi_imu, modes.slope(spec.x_imu_m))
        np.testing.assert_array_equal(st.d2phi_imu, modes.curvature(spec.x_imu_m))
        np.testing.assert_array_equal(st.phi_nozzle, modes.shape(spec.x_nozzle_m))
        np.testing.assert_array_equal(st.dphi_nozzle, modes.slope(spec.x_nozzle_m))
        np.testing.assert_array_equal(st.d2phi_nozzle, modes.curvature(spec.x_nozzle_m))
        assert st.zeta == spec.modal_damping_ratio
        np.testing.assert_allclose(st.freq_hz, modes.omega_rad_s / (2 * math.pi), rtol=1e-15)

    def test_nozzle_and_tip_stations_hit_the_end_nodes(self):
        spec = RocketSpec.from_dict(uniform_spec_dict(x_nozzle_norm=0.0, x_imu_norm=1.0))
        beam = FreeFreeBeam.from_spec(spec, 20)
        modes = beam.solve(3)
        st = modes.at_stations()
        np.testing.assert_array_equal(st.phi_nozzle, modes.phi[0, :])
        np.testing.assert_array_equal(st.dphi_nozzle, modes.phi[1, :])
        np.testing.assert_allclose(st.phi_imu, modes.phi[-2, :], atol=1e-15)       # x = L, last element
        np.testing.assert_allclose(st.dphi_imu, modes.phi[-1, :], atol=1e-15)

    def test_station_values_match_analytical_uniform_beam(self):
        """φ(x_IMU), φ'(x_IMU), φ(0), φ'(0) = -2σβ·N against the closed form."""
        spec = RocketSpec.from_dict(uniform_spec_dict(x_imu_norm=0.3))
        st = FreeFreeBeam.from_spec(spec, 40).solve(3).at_stations()
        for n in range(3):
            xi = np.array([spec.x_imu_m])
            assert st.phi_imu[n] == pytest.approx(analytic_mode(n, xi, L_REF, MU_REF, 0)[0], rel=5e-4)
            assert st.dphi_imu[n] == pytest.approx(analytic_mode(n, xi, L_REF, MU_REF, 1)[0], rel=2e-3)
            x0 = np.array([0.0])
            assert st.phi_nozzle[n] == pytest.approx(analytic_mode(n, x0, L_REF, MU_REF, 0)[0], rel=5e-4)
            assert st.dphi_nozzle[n] == pytest.approx(analytic_mode(n, x0, L_REF, MU_REF, 1)[0], rel=2e-3)

    def test_requires_stations(self):
        modes = FreeFreeBeam.uniform(L_REF, EI_REF, MU_REF, 8).solve(2)
        with pytest.raises(BeamModelError):
            modes.at_stations()


# ---------------------------------------------------------------------------
# propellant depletion
# ---------------------------------------------------------------------------

class TestDepletion:
    def test_uniform_loading_obeys_exact_mass_scaling_law(self):
        """Uniformly loaded beam: M(f) = (1 + f m_p/m_d) M(0), K fixed ⇒ ω ∝ (1+f m_p/m_d)^-1/2."""
        ratio = 14.0
        beam = FreeFreeBeam.from_spec(uniform_spec(prop_ratio=ratio), 30)
        m0 = beam.solve(3, 0.0)
        for f in (0.0, 0.01, 0.25, 0.7, 1.0):
            k = 1.0 + f * ratio
            m = beam.solve(3, f)
            np.testing.assert_allclose(m.omega_rad_s, m0.omega_rad_s / math.sqrt(k), rtol=1e-8)
            np.testing.assert_allclose(m.phi, m0.phi / math.sqrt(k), rtol=1e-6,
                                       atol=1e-8 * np.max(np.abs(m.phi)))

    def test_frequencies_fall_monotonically_with_propellant_load(self):
        """Rayleigh: M(f2) >= M(f1) for f2 > f1 with K fixed ⇒ every ω_i strictly decreases."""
        for kw in ({}, {"booster_part": "2x Liquid Side Boosters"}):
            beam = rocket_beam(60, **kw)
            prev = beam.solve(3, 0.0).omega_rad_s
            for f in np.linspace(0.1, 1.0, 10):
                cur = beam.solve(3, float(f)).omega_rad_s
                assert np.all(cur < prev)
                prev = cur

    def test_depletion_raises_frequency_by_a_large_factor_for_a_wet_vehicle(self):
        beam = rocket_beam(60)
        w_wet, w_dry = beam.solve(3, 1.0).omega_rad_s, beam.solve(3, 0.0).omega_rad_s
        assert np.all(w_dry / w_wet > 1.5)

    def test_schedule_is_exact_at_grid_points(self):
        beam = rocket_beam(40)
        sched = ModeSchedule(beam, n_modes=3, n_fractions=9)
        for f in sched.fractions[[0, 3, -1]]:
            got, ref = sched.at(float(f)), beam.solve(3, float(f)).at_stations()
            np.testing.assert_allclose(got.omega_rad_s, ref.omega_rad_s, rtol=1e-12)
            np.testing.assert_allclose(got.dphi_imu, ref.dphi_imu, rtol=1e-10)
            np.testing.assert_allclose(got.phi_nozzle, ref.phi_nozzle, rtol=1e-10)

    def test_schedule_is_exact_off_grid_for_uniform_loading(self):
        """ψ = φ√m and 1/ω² are exactly linear in f for a uniformly loaded beam."""
        beam = FreeFreeBeam.from_spec(uniform_spec(prop_ratio=14.0), 30)
        sched = ModeSchedule(beam, n_modes=3, n_fractions=3)           # deliberately coarse
        for f in (0.013, 0.2, 0.61, 0.97):
            got, ref = sched.at(f), beam.solve(3, f).at_stations()
            np.testing.assert_allclose(got.omega_rad_s, ref.omega_rad_s, rtol=1e-8)
            np.testing.assert_allclose(got.dphi_imu, ref.dphi_imu, rtol=1e-6, atol=1e-8 * np.max(np.abs(ref.dphi_imu)))
            np.testing.assert_allclose(got.d2phi_nozzle, ref.d2phi_nozzle, rtol=1e-6,
                                       atol=1e-8 * np.max(np.abs(ref.d2phi_nozzle)))

    @pytest.mark.parametrize("kw", [{}, {"booster_part": "2x Liquid Side Boosters"}])
    def test_schedule_tracks_direct_solves_on_a_real_vehicle(self, kw):
        beam = rocket_beam(60, **kw)
        sched = ModeSchedule(beam, n_modes=3)
        for f in (0.004, 0.03, 0.1, 0.37, 0.8, 0.99):
            got, ref = sched.at(f), beam.solve(3, f).at_stations()
            np.testing.assert_allclose(got.omega_rad_s, ref.omega_rad_s, rtol=3e-3)
            for name in ("phi_imu", "dphi_imu", "phi_nozzle", "dphi_nozzle"):
                a, b = getattr(got, name), getattr(ref, name)
                assert np.max(np.abs(a - b)) <= 2e-2 * np.max(np.abs(b))

    def test_schedule_frequencies_decrease_monotonically(self):
        sched = ModeSchedule(rocket_beam(40), n_modes=3)
        w = np.array([sched.at(f).omega_rad_s for f in np.linspace(0.0, 1.0, 41)])
        assert np.all(np.diff(w, axis=0) < 0.0)

    def test_schedule_clamps_fraction_and_rejects_non_finite(self):
        sched = ModeSchedule(rocket_beam(30), n_modes=2)
        np.testing.assert_array_equal(sched.at(-0.2).omega_rad_s, sched.at(0.0).omega_rad_s)
        np.testing.assert_array_equal(sched.at(1.7).omega_rad_s, sched.at(1.0).omega_rad_s)
        for bad in (float("nan"), float("inf")):
            with pytest.raises(BeamModelError):
                sched.at(bad)

    def test_fraction_from_propellant_mass(self):
        spec = RocketSpec.from_parts()
        sched = ModeSchedule(FreeFreeBeam.from_spec(spec, 30), n_modes=2)
        assert sched.fraction_from_mass(spec.propellant_mass_kg) == pytest.approx(1.0, rel=1e-12)
        assert sched.fraction_from_mass(0.25 * spec.propellant_mass_kg) == pytest.approx(0.25, rel=1e-12)
        assert sched.fraction_from_mass(-5.0) == 0.0
        np.testing.assert_array_equal(sched.at_propellant_mass(0.4 * spec.propellant_mass_kg).omega_rad_s,
                                      sched.at(0.4).omega_rad_s)

    def test_propellant_free_vehicle_gives_a_constant_schedule(self):
        beam = FreeFreeBeam.from_spec(uniform_spec(prop_ratio=0.0), 20)
        sched = ModeSchedule(beam, n_modes=2, n_fractions=5)
        np.testing.assert_allclose(sched.at(0.0).omega_rad_s, sched.at(1.0).omega_rad_s, rtol=1e-13)
        with pytest.raises(BeamModelError):
            sched.fraction_from_mass(100.0)

    @pytest.mark.parametrize("bad", [1, 0, 2.5, True])
    def test_rejects_bad_grid_size(self, bad):
        with pytest.raises(BeamModelError):
            ModeSchedule(rocket_beam(20), n_fractions=bad)