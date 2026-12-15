#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "blastingpy/heading.hpp"

namespace hd = blastingpy::heading;
using blastingpy::pattern::Point;
using hd::Zone;

namespace {
void expect_rel(double actual, double expected, double rel) { EXPECT_NEAR(actual, expected, rel * std::fabs(expected)); }

// Galería del artículo: 4,5 × 4,0 m, buffer a Rd = 0,5 cada 0,70 m, arrastres con Rd = 0,7.
hd::LayoutParams paper_params() { return {0.5, 0.7, 0.7, 1.2, 0.5}; }

// Distancia a la cadena perimetral: todos los lados menos el piso (el lado horizontal en y = y_floor).
double chain_distance(const std::vector<Point>& poly, double x, double y, double y_floor = 0.0) {
    double d = INFINITY;
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % poly.size()];
        if (std::fabs(a.y - y_floor) < 1e-9 && std::fabs(b.y - y_floor) < 1e-9) continue;
        d = std::min(d, blastingpy::pattern::detail::segment_distance(x, y, a.x, a.y, b.x, b.y));
    }
    return d;
}

std::vector<hd::FaceHole> of_zone(const hd::FaceLayout& lay, Zone z) {
    std::vector<hd::FaceHole> out;
    for (const auto& h : lay.holes)
        if (h.zone == z) out.push_back(h);
    return out;
}

bool inside_or_on(const std::vector<Point>& poly, double x, double y) {
    bool in = false;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        if (blastingpy::pattern::detail::segment_distance(x, y, poly[i].x, poly[i].y, poly[j].x, poly[j].y) < 1e-9)
            return true;
        if ((poly[i].y > y) != (poly[j].y > y) &&
            x < poly[j].x + (y - poly[j].y) * (poly[i].x - poly[j].x) / (poly[i].y - poly[j].y))
            in = !in;
    }
    return in;
}

void expect_throws_with(const std::function<void()>& f, const std::string& text) {
    try {
        f();
        FAIL() << "did not throw; expected: " << text;
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
    }
}

// Rectángulo de 5 × 4 con una hornacina de 1 × 1 en el hastial derecho, antihoraria.
std::vector<Point> with_niche() {
    return {{-2.5, 0}, {2.5, 0}, {2.5, 1.5}, {3.5, 1.5}, {3.5, 2.5}, {2.5, 2.5}, {2.5, 4}, {-2.5, 4}};
}
}  // namespace

TEST(HeadingSection, ArchedAreaMatchesFormula) {
    for (double r : {2.25, 1.5}) {
        const double a = 4.5, h = 4.0;
        const auto poly = hd::section(a, h, r, hd::Shape::Arched, 0.005);
        const double expected = std::numbers::pi * r * r / 2 + r * (a - 2 * r) + a * (h - r);
        expect_rel(hd::polygon_area_m2(poly), expected, 1e-3);
        // Piso en y = 0 de −A/2 a A/2, abierta (último ≠ primero).
        EXPECT_DOUBLE_EQ(poly[0].x, -a / 2);
        EXPECT_DOUBLE_EQ(poly[0].y, 0.0);
        EXPECT_DOUBLE_EQ(poly[1].x, a / 2);
        EXPECT_DOUBLE_EQ(poly[1].y, 0.0);
        EXPECT_FALSE(poly.back().x == poly.front().x && poly.back().y == poly.front().y);
    }
}

TEST(HeadingSection, RectangularIsBox) {
    const auto poly = hd::section(4.5, 4.0, NAN, hd::Shape::Rectangular);
    expect_rel(hd::polygon_area_m2(poly), 4.5 * 4.0, 1e-12);
}

TEST(HeadingSection, BadCrownRadiusThrows) {
    expect_throws_with([] { hd::section(4.5, 4.0, 2.3, hd::Shape::Arched); }, "crown_radius_m");
    expect_throws_with([] { hd::section(4.5, 1.0, 1.5, hd::Shape::Arched); }, "crown_radius_m");
}

TEST(HeadingSection, NoHorizontalFloorThrows) {
    const std::vector<Point> trapezoid{{0, 0}, {4, 0.5}, {3.5, 3}, {0.5, 3}};  // lado bajo inclinado
    expect_throws_with([&] { hd::layout(trapezoid, paper_params()); }, "horizontal floor");
}

TEST(HeadingCoverage, DiskOverSquareIsFull) {
    const std::vector<Point> square{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const std::vector<hd::FaceHole> holes{{1, Zone::Stoping, -1, 0.5, 0.5, 1.0, true, false}};
    const auto c = hd::coverage(square, holes);
    EXPECT_DOUBLE_EQ(c.fraction, 1.0);
    EXPECT_NEAR(c.uncovered_m2, 0.0, 1e-12);
    EXPECT_TRUE(c.uncovered.empty());
}

TEST(HeadingCoverage, TwoSmallDisks) {
    const std::vector<Point> square{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const std::vector<hd::FaceHole> holes{{1, Zone::Stoping, -1, 0.25, 0.25, 0.1, true, false},
                                          {2, Zone::Stoping, -1, 0.75, 0.75, 0.1, true, false},
                                          {3, Zone::Relief, -1, 0.5, 0.5, 0.0, false, false}};  // rd = 0 no cubre
    const auto c = hd::coverage(square, holes, 0.005);
    expect_rel(c.fraction, 2 * std::numbers::pi * 0.01, 0.05);
    expect_rel(c.uncovered_m2, 1 - 2 * std::numbers::pi * 0.01, 0.01);
    EXPECT_FALSE(c.uncovered.empty());
}

TEST(HeadingLayout, BufferAtRdFromPerimeter) {
    const auto poly = hd::section(4.5, 4.0, 2.25, hd::Shape::Arched);
    const auto p = paper_params();
    const auto lay = hd::layout(poly, p);
    const auto buffer = of_zone(lay, Zone::Buffer);
    ASSERT_GE(buffer.size(), 3u);
    for (const auto& h : buffer) {
        EXPECT_NEAR(chain_distance(poly, h.x, h.y), p.buffer_rd_m, 1e-6) << h.id;
        EXPECT_GE(h.y, p.lifter_rd_m - 1e-9);
        EXPECT_DOUBLE_EQ(h.rd_m, p.buffer_rd_m);
        EXPECT_TRUE(h.charged);
        EXPECT_FALSE(h.fill);
        EXPECT_EQ(h.square, -1);
    }
    // Vecinos sobre la curva: el orden de la curva es el de y creciente por la derecha y decreciente por la izquierda.
    auto sorted = buffer;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        const auto key = [](const hd::FaceHole& h) { return h.x >= 0 ? h.y : 8.0 - h.y; };
        return key(a) < key(b);
    });
    for (std::size_t i = 0; i + 1 < sorted.size(); ++i)
        EXPECT_LE(std::hypot(sorted[i + 1].x - sorted[i].x, sorted[i + 1].y - sorted[i].y), p.buffer_spacing_m + 1e-9);
    // Ambos extremos en y = lifter_rd_m.
    EXPECT_NEAR(sorted.front().y, p.lifter_rd_m, 1e-6);
    EXPECT_NEAR(sorted.back().y, p.lifter_rd_m, 1e-6);
    EXPECT_FALSE(lay.fill_cap_hit);
    expect_rel(lay.area_m2, hd::polygon_area_m2(poly), 1e-12);
}

TEST(HeadingLayout, ContourOnPerimeterAndLiftersOnFloor) {
    const auto p = paper_params();
    for (auto shape : {hd::Shape::Arched, hd::Shape::Rectangular}) {
        const auto poly = hd::section(4.5, 4.0, 2.25, shape);
        const auto lay = hd::layout(poly, p);
        const auto contour = of_zone(lay, Zone::Contour);
        ASSERT_GE(contour.size(), 3u);
        for (const auto& h : contour) {
            EXPECT_NEAR(chain_distance(poly, h.x, h.y), 0.0, 1e-6) << h.id;
            EXPECT_GT(h.rd_m, 0.0);
        }
        const auto lifters = of_zone(lay, Zone::Lifter);
        ASSERT_EQ(lifters.size(), 5u);  // ⌈4,5 / 1,2⌉ + 1
        for (const auto& h : lifters) {
            EXPECT_NEAR(h.y, 0.0, 1e-12);
            EXPECT_DOUBLE_EQ(h.rd_m, p.lifter_rd_m);
        }
        EXPECT_NEAR(lifters.front().x, -2.25, 1e-12);  // de izquierda a derecha
        EXPECT_NEAR(lifters.back().x, 2.25, 1e-12);
        // Rectangular: un contorno en cada esquina del techo.
        if (shape == hd::Shape::Rectangular)
            for (double cx : {-2.25, 2.25})
                EXPECT_TRUE(std::any_of(contour.begin(), contour.end(), [&](const auto& h) {
                    return std::hypot(h.x - cx, h.y - 4.0) < 1e-9;
                })) << cx;
    }
}

TEST(HeadingLayout, IdsByZoneAndAngle) {
    const auto lay = hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), paper_params());
    for (std::size_t i = 0; i < lay.holes.size(); ++i) EXPECT_EQ(lay.holes[i].id, int(i) + 1);
    for (std::size_t i = 0; i + 1 < lay.holes.size(); ++i)
        EXPECT_LE(int(lay.holes[i].zone), int(lay.holes[i + 1].zone));
}

TEST(HeadingLayout, ContourSpacingFlagsIds) {
    auto p = paper_params();
    p.contour_spacing_m = 0.1;  // menor que cualquier tramo: todos pasan
    const auto lay = hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p);
    EXPECT_EQ(lay.contour_over_ids.size(), of_zone(lay, Zone::Contour).size());
    p.contour_spacing_m = 10.0;
    EXPECT_TRUE(hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p).contour_over_ids.empty());
}

TEST(HeadingLayout, SectionTooSmallThrows) {
    const auto p = paper_params();
    // Piso más angosto que 2·Rd del buffer.
    expect_throws_with([&] { hd::layout(hd::section(0.8, 4.0, NAN, hd::Shape::Rectangular), p); },
                       "the section is too small for buffer_rd_m");
    // Techo a 1 m: la curva del buffer (y = 0,5) queda bajo lifter_rd_m = 0,7 y desaparece.
    expect_throws_with([&] { hd::layout(hd::section(4.5, 1.0, NAN, hd::Shape::Rectangular), p); },
                       "the section is too small for buffer_rd_m");
}

TEST(HeadingLayout, SpacingAboveTwoRdThrows) {
    const auto poly = hd::section(4.5, 4.0, 2.25, hd::Shape::Arched);
    auto p = paper_params();
    p.buffer_spacing_m = 1.01;
    expect_throws_with([&] { hd::layout(poly, p); }, "buffer_spacing_m");
    p = paper_params();
    p.lifter_spacing_m = 1.41;
    expect_throws_with([&] { hd::layout(poly, p); }, "lifter_spacing_m");
}

TEST(HeadingLayout, UtmClockwiseClosedMatchesLocal) {
    const double ox = 500000, oy = 8600000;
    for (auto shape : {hd::Shape::Arched, hd::Shape::Rectangular}) {
        const auto local = hd::section(4.5, 4.0, 2.25, shape);
        std::vector<Point> utm;
        for (auto it = local.rbegin(); it != local.rend(); ++it) utm.push_back({it->x + ox, it->y + oy});
        utm.push_back(utm.front());  // horaria y cerrada
        const auto a = hd::layout(local, paper_params());
        const auto b = hd::layout(utm, paper_params());
        ASSERT_EQ(a.holes.size(), b.holes.size());
        for (std::size_t i = 0; i < a.holes.size(); ++i) {
            EXPECT_EQ(a.holes[i].zone, b.holes[i].zone);
            EXPECT_NEAR(b.holes[i].x - ox, a.holes[i].x, 1e-6);
            EXPECT_NEAR(b.holes[i].y - oy, a.holes[i].y, 1e-6);
            EXPECT_NEAR(b.holes[i].rd_m, a.holes[i].rd_m, 1e-6);
        }
        EXPECT_NEAR(a.coverage, b.coverage, 1e-3);
        expect_rel(b.area_m2, a.area_m2, 1e-9);
    }
}

TEST(HeadingLayout, NonConvexStillCovered) {
    const auto poly = with_niche();
    // 0,4: el buffer entra en la hornacina; 0,6: la salta, rodeando sus esquinas entrantes.
    for (double rd : {0.4, 0.6}) {
        const hd::LayoutParams p{rd, 1.4 * rd, 0.7, 1.2, 0.5};
        const auto lay = hd::layout(poly, p);
        const auto buffer = of_zone(lay, Zone::Buffer);
        ASSERT_GE(buffer.size(), 3u);
        for (const auto& h : buffer) EXPECT_NEAR(chain_distance(poly, h.x, h.y), rd, 1e-6) << rd << " " << h.id;
        for (const auto& h : lay.holes) EXPECT_TRUE(inside_or_on(poly, h.x, h.y)) << rd << " " << h.id;
        const bool enters = std::any_of(buffer.begin(), buffer.end(), [](const auto& h) { return h.x > 2.5; });
        EXPECT_EQ(enters, rd < 0.5) << rd;
    }
}
