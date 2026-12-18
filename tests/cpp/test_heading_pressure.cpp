#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "blastingpy/heading.hpp"

namespace hd = blastingpy::heading;
using blastingpy::Verification;

namespace {
void expect_rel(double actual, double expected, double rel) { EXPECT_NEAR(actual, expected, rel * std::fabs(expected)); }
}  // namespace

TEST(HeadingPressure, AnfoExplosionPressure) {
    expect_rel(hd::explosion_pressure_mpa(820, 3.9), 1559.025, 1e-12);
    EXPECT_NEAR(hd::explosion_pressure_mpa(820, 3.9), 1560, 1.0);  // HJ redondea
    expect_rel(hd::detonation_pressure_mpa(820, 3.9), 2 * hd::explosion_pressure_mpa(820, 3.9), 1e-12);
}

TEST(HeadingPressure, DecoupledAnfoExample) {
    const auto w = hd::wall_pressure(1560, 820, 54, 30);
    expect_rel(w.v_h, 3.95, 0.005);
    expect_rel(w.pw_ideal_mpa, 482, 0.005);
    expect_rel(w.alpha_h, 0.17, 0.01);
}

// HJ imprime alfa_e = 0,56 y Pw = 272 MPa: es errata, no se usan. Aquí se siguen las ecuaciones 10, 12 y 13.
TEST(HeadingPressure, CoVolumeFollowsItsEquations) {
    const auto w = hd::wall_pressure(1560, 820, 54, 30);
    const double alpha_e = 1.1 * std::exp(-0.473 * (1.0 / 0.82));
    expect_rel(w.alpha_e, alpha_e, 1e-12);
    expect_rel(w.pw_mpa, 1560 * (1 / 0.82 - alpha_e) / (w.v_h - w.alpha_h), 1e-12);
}

TEST(HeadingPressure, CoupledChargeGivesExplosionPressure) {
    const auto w = hd::wall_pressure(1560, 820, 45, 45);
    expect_rel(w.pw_mpa, 1560, 1e-12);
    expect_rel(w.pw_ideal_mpa, 1560, 1e-12);
}

// ρ = 1500 -> υe = 0,667 < αe = 0,80: la relación de covolumen está fuera de rango, Pw con covolumen es NaN.
TEST(HeadingPressure, CoVolumeOutOfRangeGivesNaN) {
    const double pe = hd::explosion_pressure_mpa(1500, 5.0);
    const auto coupled = hd::wall_pressure(pe, 1500, 38, 38);
    EXPECT_TRUE(std::isnan(coupled.pw_mpa));
    expect_rel(coupled.pw_ideal_mpa, pe, 1e-12);
    const auto decoupled = hd::wall_pressure(pe, 1500, 38, 32);
    EXPECT_TRUE(decoupled.v_e <= decoupled.alpha_e);
    EXPECT_TRUE(std::isnan(decoupled.pw_mpa));
    // Emulsión a 1150 kg/m3: dentro de rango, presión finita y positiva.
    const auto emulsion = hd::wall_pressure(hd::explosion_pressure_mpa(1150, 5.0), 1150, 45, 38);
    EXPECT_TRUE(std::isfinite(emulsion.pw_mpa));
    EXPECT_GT(emulsion.pw_mpa, 0.0);
}

TEST(HeadingPressure, Rejects) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(hd::wall_pressure(1560, 820, 30, 54), std::invalid_argument);
    EXPECT_THROW(hd::wall_pressure(1560, 2.65, 54, 30), std::invalid_argument);
    EXPECT_THROW(hd::detonation_pressure_mpa(820, 0), std::invalid_argument);
    EXPECT_THROW(hd::explosion_pressure_mpa(820, nan), std::invalid_argument);
    EXPECT_THROW(hd::wall_pressure(nan, 820, 54, 30), std::invalid_argument);
}

TEST(HeadingPressure, InfoMarks) {
    const auto w = hd::wall_pressure(1560, 820, 54, 30);
    EXPECT_EQ(w.info.verification, Verification::PrimaryLaterAuthors);
    EXPECT_NE(w.info.source.find("Hustrulid & Johnson (2008)"), std::string::npos);
}

// I5: las presiones de detonación y de explosión también llevan su MethodInfo (HJ p. 7, ecs. 1 y 3).
TEST(HeadingPressure, PressureInfo) {
    const auto pd = hd::detonation_pressure_info(), pe = hd::explosion_pressure_info();
    EXPECT_EQ(pd.method_id, "HJ2008-detonation-pressure");
    EXPECT_EQ(pe.method_id, "HJ2008-explosion-pressure");
    for (const auto& info : {pd, pe}) EXPECT_EQ(info.verification, Verification::Primary);
    EXPECT_EQ(pd.source, "Hustrulid & Johnson (2008), NIOSH, PDF p. 7, eq. 1");
    EXPECT_EQ(pe.source, "Hustrulid & Johnson (2008), NIOSH, PDF p. 7, eq. 3");
}
