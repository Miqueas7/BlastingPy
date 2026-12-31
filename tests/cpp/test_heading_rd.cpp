#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "blastingpy/heading.hpp"

namespace hd = blastingpy::heading;
using blastingpy::Verification;

namespace {
void expect_rel(double actual, double expected, double rel) { EXPECT_NEAR(actual, expected, rel * std::fabs(expected)); }
}  // namespace

TEST(HeadingRd, AnfoIn38mmGranite) {
    const auto r = hd::rd_energy(38, 820, 1.0, 2650);
    expect_rel(r.rd_over_rh, 25.0, 1e-12);
    expect_rel(r.rd_m, 0.475, 1e-12);
    expect_rel(r.rd_m, 0.48, 0.02);  // HJ p. 11
}

TEST(HeadingRd, EmulsionByEnergy) {
    const auto r = hd::rd_energy(38, 1150, 0.88, 2650);
    expect_rel(r.rd_over_rh, 27.8, 0.005);
    expect_rel(r.rd_m, 0.53, 0.01);
}

TEST(HeadingRd, EmulsionByPressure) {
    const auto r = hd::rd_pressure(38, 3150, 1550, 2650);
    expect_rel(r.rd_over_rh, 35.6, 0.005);
    expect_rel(r.rd_m, 0.68, 0.01);
}

TEST(HeadingRd, AshIsKbTimesRadius) { expect_rel(hd::rd_ash(38, 25).rd_m, 0.475, 1e-12); }

TEST(HeadingRd, RockDensityEntersUnderSquareRoot) {
    // 6000 = 4·1500: Rd/rh a 6000 es la mitad que a 1500.
    expect_rel(hd::rd_energy(38, 820, 1.0, 6000).rd_over_rh, hd::rd_energy(38, 820, 1.0, 1500).rd_over_rh / 2, 1e-12);
    expect_rel(hd::rd_pressure(38, 3150, 1550, 6000).rd_over_rh,
               hd::rd_pressure(38, 3150, 1550, 1500).rd_over_rh / 2, 1e-12);
}

TEST(HeadingRd, RejectsGramsPerCubicCentimetre) {
    try {
        hd::rd_energy(38, 820, 1.0, 2.65);
        FAIL() << "expected throw";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("not 2.65"), std::string::npos) << e.what();
    }
    EXPECT_THROW(hd::rd_pressure(38, 3150, 1550, 2.65), std::invalid_argument);
    EXPECT_THROW(hd::rd_energy(38, 0.82, 1.0, 2650), std::invalid_argument);
}

// HJ no trae ejemplo numérico de la ec. 27.
TEST(HeadingContour, MaxSpacingIsEq27AtUcs) {
    expect_rel(hd::contour_spacing_max_m(38, 200, 10), 0.038 * 21, 1e-12);
    expect_rel(hd::contour_spacing_max_m(38, 200, 10), hd::contour_spacing_m(38, 200, 10), 1e-12);
}

TEST(HeadingRd, InfoMarks) {
    for (const auto& info : {hd::rd_ash(38, 25).info, hd::rd_energy(38, 820, 1.0, 2650).info,
                             hd::rd_pressure(38, 3150, 1550, 2650).info}) {
        EXPECT_EQ(info.verification, Verification::Primary);
        EXPECT_NE(info.source.find("PDF p. 1"), std::string::npos);
    }
}

// I5: el espaciamiento del contorno lleva su MethodInfo (HJ p. 14, ecs. 27-28).
TEST(HeadingContour, Info) {
    const auto info = hd::contour_spacing_info();
    EXPECT_EQ(info.method_id, "HJ2008-contour-spacing");
    EXPECT_EQ(info.verification, Verification::Primary);
    EXPECT_EQ(info.source, "Hustrulid & Johnson (2008), NIOSH, PDF p. 14, eq. 27-28");
}

TEST(HeadingRd, ExactSources) {
    const std::string head = "Hustrulid & Johnson (2008), NIOSH, PDF p. ";
    EXPECT_EQ(hd::rd_ash(38, 25).info.source, head + "11, eq. 17");
    EXPECT_EQ(hd::rd_energy(38, 820, 1.0, 2650).info.source, head + "11, eq. 19");
    EXPECT_EQ(hd::rd_pressure(38, 3150, 1550, 2650).info.source, head + "12, eq. 20");
}

TEST(HeadingRd, AshRatioIsKb) { EXPECT_DOUBLE_EQ(hd::rd_ash(38, 27.5).rd_over_rh, 27.5); }

TEST(HeadingContour, RejectsNamingTheParameter) {
    const auto expect_param = [](const auto& f, const std::string& name) {
        try {
            f();
            ADD_FAILURE() << "did not throw: " << name;
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            EXPECT_EQ(what.find("Domain error [BlastingPy]: parameter '" + name + "'"), 0u) << what;
        }
    };
    expect_param([] { hd::contour_spacing_m(0, 100, 10); }, "hole_diameter_mm");
    expect_param([] { hd::contour_spacing_m(38, -1, 10); }, "wall_pressure_mpa");
    expect_param([] { hd::contour_spacing_m(38, 100, 0); }, "tensile_strength_mpa");
    expect_param([] { hd::contour_spacing_m(38, 100, -10); }, "tensile_strength_mpa");
    expect_param([] { hd::contour_spacing_max_m(38, 0, 10); }, "ucs_mpa");
}
