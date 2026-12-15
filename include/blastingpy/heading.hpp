/**
 * @file heading.hpp
 * @brief Frente subterráneo por presión de gases: presiones de detonación, de explosión y en la pared del taladro.
 *
 * Hustrulid y Johnson (2008), «Drift round design based on gas pressure», NIOSH [Primary]. Páginas del PDF:
 * - Presión de detonación Pd = ρe·D²/4 (ec. 1, p. 7) y de explosión Pe = ρe·D²/8 (ec. 3, p. 7), con ρe en kg/m³ y
 *   D en km/s da MPa.
 * - Presión en la pared Pw (pp. 9-10): volúmenes específicos υe = 1/ρe (g/cm³ → cm³/g) y υh = (dh/de)²·υe (ec. 7).
 *   Ideal (sin covolumen): Pw = Pe·υe/υh (ec. 8). Con covolumen: Pw = Pe·(υe − αe)/(υh − αh) (ec. 10).
 * - Covolumen α = 1,1·e^(−0,473·υ) (ecs. 12-13) [PrimaryLaterAuthors: la relación es de Hustrulid (2007) y HJ la
 *   reproduce]. El exponente MULTIPLICA a υ. El texto de la ec. 11 lo muestra dividiendo: es errata; solo
 *   multiplicando sale αh = 0,17 del ejemplo (ANFO 820 kg/m³, dh 54 mm, de 30 mm).
 * - Rango: α supera a υ cuando υ < ~0,77 cm³/g (ρe > ~1300 kg/m³). Ahí la relación de Hustrulid (2007) está fuera
 *   de su rango (υ <= α) y wall_pressure devuelve pw_mpa = NaN; pw_ideal_mpa, v_*, alpha_* siguen valiendo.
 * - Errata: HJ imprime αe = 0,56 y Pw = 272 MPa (pp. 9-10); no coinciden con sus propias ecuaciones y no se usan.
 *
 * Las fórmulas se programan en las unidades de HJ (g/cm³, cm³/g, km/s, MPa); las entradas llegan en SI (kg/m³, mm).
 * Las entradas no admiten NaN ni infinito; los errores son de dominio (ver validation.hpp).
 */

#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "blastingpy/method_info.hpp"
#include "blastingpy/validation.hpp"

namespace blastingpy::heading {

namespace detail {
inline void require_explosive_density(double rho, const std::string& name) {
    validation::require_finite(rho, name);
    if (rho < 300.0 || rho > 2500.0)
        validation::detail::fail(name, "must be within [300, 2500] kg/m3 (e.g. 820, not 0.82)", rho);
}
inline void require_rock_density(double rho, const std::string& name) {
    validation::require_finite(rho, name);
    if (rho < 1000.0 || rho > 6000.0)
        validation::detail::fail(name, "must be within [1000, 6000] kg/m3 (e.g. 2650, not 2.65)", rho);
}
}  // namespace detail

/// Pd = ρe·D²/4 (HJ p. 7, ec. 1). MPa.
inline double detonation_pressure_mpa(double explosive_density_kg_m3, double vod_km_s) {
    detail::require_explosive_density(explosive_density_kg_m3, "explosive_density_kg_m3");
    validation::require_positive(vod_km_s, "vod_km_s");
    return explosive_density_kg_m3 * vod_km_s * vod_km_s / 4.0;
}

/// Pe = ρe·D²/8 (HJ p. 7, ec. 3). MPa.
inline double explosion_pressure_mpa(double explosive_density_kg_m3, double vod_km_s) {
    return 0.5 * detonation_pressure_mpa(explosive_density_kg_m3, vod_km_s);
}

struct WallPressure {
    double pw_mpa, pw_ideal_mpa, v_e, v_h, alpha_e, alpha_h;  // v_* y alpha_* en cm3/g
    MethodInfo info;
};

inline WallPressure wall_pressure(double explosion_pressure_mpa, double explosive_density_kg_m3,
                                  double hole_diameter_mm, double charge_diameter_mm) {
    validation::require_positive(explosion_pressure_mpa, "explosion_pressure_mpa");
    detail::require_explosive_density(explosive_density_kg_m3, "explosive_density_kg_m3");
    validation::require_positive(hole_diameter_mm, "hole_diameter_mm");
    validation::require_positive(charge_diameter_mm, "charge_diameter_mm");
    validation::require(charge_diameter_mm <= hole_diameter_mm, "charge_diameter_mm",
                        "must not exceed hole_diameter_mm", charge_diameter_mm);

    const double v_e = 1000.0 / explosive_density_kg_m3;
    const double ratio = hole_diameter_mm / charge_diameter_mm;
    const double v_h = ratio * ratio * v_e;
    const double alpha_e = 1.1 * std::exp(-0.473 * v_e);
    const double alpha_h = 1.1 * std::exp(-0.473 * v_h);
    // Fuera del rango de la relación de covolumen (υ <= α) no hay presión con covolumen: NaN, no un valor negativo.
    const double pw = (v_e <= alpha_e || v_h <= alpha_h)
                          ? std::numeric_limits<double>::quiet_NaN()
                          : explosion_pressure_mpa * (v_e - alpha_e) / (v_h - alpha_h);
    return {pw,
            explosion_pressure_mpa * v_e / v_h,
            v_e,
            v_h,
            alpha_e,
            alpha_h,
            {"HJ2008-wall-pressure", Verification::PrimaryLaterAuthors,
             "Hustrulid & Johnson (2008), NIOSH, PDF p. 9-10, eq. 7, 8, 10, 12-13; covolume relation from "
             "Hustrulid (2007)"}};
}

struct DamageRadius {
    double rd_m, rd_over_rh;
    MethodInfo info;
};

/// Rd = K_B·rh (HJ p. 11, ec. 17).
inline DamageRadius rd_ash(double hole_diameter_mm, double k_b) {
    validation::require_positive(hole_diameter_mm, "hole_diameter_mm");
    validation::require_positive(k_b, "k_b");
    return {k_b * hole_diameter_mm / 2000.0, k_b,
            {"HJ2008-rd-ash", Verification::Primary, "Hustrulid & Johnson (2008), NIOSH, PDF p. 11, eq. 17"}};
}

/// Rd/rh = 25·√(ρe·s/ρANFO)·√(2,65/ρroca) (HJ p. 11, ec. 19; densidades en g/cm3 dentro).
inline DamageRadius rd_energy(double hole_diameter_mm, double explosive_density_kg_m3, double weight_strength_anfo,
                              double rock_density_kg_m3, double anfo_density_kg_m3 = 820.0) {
    validation::require_positive(hole_diameter_mm, "hole_diameter_mm");
    detail::require_explosive_density(explosive_density_kg_m3, "explosive_density_kg_m3");
    detail::require_explosive_density(anfo_density_kg_m3, "anfo_density_kg_m3");
    validation::require_positive(weight_strength_anfo, "weight_strength_anfo");
    detail::require_rock_density(rock_density_kg_m3, "rock_density_kg_m3");
    const double ratio = 25.0 * std::sqrt(explosive_density_kg_m3 / 1000.0 * weight_strength_anfo /
                                          (anfo_density_kg_m3 / 1000.0)) *
                         std::sqrt(2.65 / (rock_density_kg_m3 / 1000.0));
    return {ratio * hole_diameter_mm / 2000.0, ratio,
            {"HJ2008-rd-energy", Verification::Primary, "Hustrulid & Johnson (2008), NIOSH, PDF p. 11, eq. 19"}};
}

/// Rd/rh = 25·√(Pe/Pe_ANFO)·√(2,65/ρroca) (HJ p. 12, ec. 20); la fuente lo recomienda.
inline DamageRadius rd_pressure(double hole_diameter_mm, double explosive_pressure_mpa, double anfo_pressure_mpa,
                                double rock_density_kg_m3) {
    validation::require_positive(hole_diameter_mm, "hole_diameter_mm");
    validation::require_positive(explosive_pressure_mpa, "explosive_pressure_mpa");
    validation::require_positive(anfo_pressure_mpa, "anfo_pressure_mpa");
    detail::require_rock_density(rock_density_kg_m3, "rock_density_kg_m3");
    const double ratio =
        25.0 * std::sqrt(explosive_pressure_mpa / anfo_pressure_mpa) * std::sqrt(2.65 / (rock_density_kg_m3 / 1000.0));
    return {ratio * hole_diameter_mm / 2000.0, ratio,
            {"HJ2008-rd-pressure", Verification::Primary, "Hustrulid & Johnson (2008), NIOSH, PDF p. 12, eq. 20"}};
}

/// S = 2rh·(Pw + σt)/σt (HJ p. 14, ec. 27). m.
inline double contour_spacing_m(double hole_diameter_mm, double wall_pressure_mpa, double tensile_strength_mpa) {
    validation::require_positive(hole_diameter_mm, "hole_diameter_mm");
    validation::require_positive(wall_pressure_mpa, "wall_pressure_mpa");
    validation::require_positive(tensile_strength_mpa, "tensile_strength_mpa");
    return hole_diameter_mm / 1000.0 * (wall_pressure_mpa + tensile_strength_mpa) / tensile_strength_mpa;
}

/// Ec. 27 con Pw = σc (HJ p. 14, ec. 28): espaciamiento máximo. m.
inline double contour_spacing_max_m(double hole_diameter_mm, double ucs_mpa, double tensile_strength_mpa) {
    validation::require_positive(ucs_mpa, "ucs_mpa");
    return contour_spacing_m(hole_diameter_mm, ucs_mpa, tensile_strength_mpa);
}

}  // namespace blastingpy::heading
