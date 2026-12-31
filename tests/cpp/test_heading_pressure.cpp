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
    // α = 1,1·e^(−0,473/υ) (HJ ec. 11; Hustrulid 2007, ecs. 55-57). HJ imprime αh 0,17, αe 0,56 y Pw 272: errata.
    expect_rel(w.alpha_h, 0.976, 0.005);
    expect_rel(w.alpha_e, 0.746, 0.005);
    expect_rel(w.pw_mpa, 248.1, 0.002);
}

TEST(HeadingPressure, CoVolumeFollowsItsEquations) {
    const auto w = hd::wall_pressure(1560, 820, 54, 30);
    const double alpha_e = 1.1 * std::exp(-0.473 / (1.0 / 0.82));
    expect_rel(w.alpha_e, alpha_e, 1e-12);
    expect_rel(w.pw_mpa, 1560 * (1 / 0.82 - alpha_e) / (w.v_h - w.alpha_h), 1e-12);
}

TEST(HeadingPressure, CoupledChargeGivesExplosionPressure) {
    for (double rho : {820.0, 1500.0, 2500.0}) {  // HJ p. 7: carga acoplada, Pw = Pe, también en explosivos densos
        const auto w = hd::wall_pressure(1560, rho, 45, 45);
        expect_rel(w.pw_mpa, 1560, 1e-12);
        expect_rel(w.pw_ideal_mpa, 1560, 1e-12);
    }
}

// Ejemplos publicados de Hustrulid (2007), PDF pp. 22-23: Kleen Cut C, E y U en 50,8 mm con 28,7 mm de carga.
TEST(HeadingPressure, Hustrulid2007PublishedExamples) {
    expect_rel(hd::wall_pressure(hd::explosion_pressure_mpa(920, 4.268), 920, 50.8, 28.7).pw_mpa, 321, 0.003);
    expect_rel(hd::wall_pressure(hd::explosion_pressure_mpa(580, 2.805), 580, 50.8, 28.7).pw_mpa, 115, 0.005);
    expect_rel(hd::wall_pressure(hd::explosion_pressure_mpa(760, 2.805), 760, 50.8, 28.7).pw_mpa, 130, 0.005);
}

// Con α dividiendo, υ − α > 0 en todo el rango admitido de densidad (300 a 2500 kg/m3): siempre hay presión.
TEST(HeadingPressure, DenseExplosivesHavePressure) {
    for (double rho : {1150.0, 1300.0, 1600.0, 2500.0}) {
        const auto w = hd::wall_pressure(hd::explosion_pressure_mpa(rho, 5.0), rho, 45, 22);
        EXPECT_GT(w.v_e, w.alpha_e);
        EXPECT_GT(w.pw_mpa, 0.0);
    }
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
    EXPECT_EQ(w.info.verification, Verification::Primary);
    EXPECT_NE(w.info.source.find("Hustrulid (2007)"), std::string::npos);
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

// Cada rechazo nombra su parámetro, no solo lanza std::invalid_argument.
TEST(HeadingPressure, RejectsNamingTheParameter) {
    const auto message = [](const auto& f) -> std::string {
        try {
            f();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "did not throw";
    };
    const std::string prefix = "Domain error [BlastingPy]: parameter ";
    EXPECT_EQ(message([] { hd::wall_pressure(1560, 820, 30, 54); }).find(prefix + "'charge_diameter_mm'"), 0u);
    const auto rho = message([] { hd::wall_pressure(1560, 2.65, 54, 30); });
    EXPECT_EQ(rho.find(prefix + "'explosive_density_kg_m3'"), 0u) << rho;
    EXPECT_NE(rho.find("not 0.82"), std::string::npos) << rho;
    EXPECT_EQ(message([] { hd::detonation_pressure_mpa(820, 0); }).find(prefix + "'vod_km_s'"), 0u);
    EXPECT_EQ(message([] { hd::explosion_pressure_mpa(820, NAN); }).find(prefix + "'vod_km_s'"), 0u);
    EXPECT_EQ(message([] { hd::wall_pressure(NAN, 820, 54, 30); }).find(prefix + "'explosion_pressure_mpa'"), 0u);
}
