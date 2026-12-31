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

// Sección de prueba semicircular de 4,5 × 4,0 m: buffer a Rd = 0,5 cada 0,70 m, arrastres con Rd = 0,7.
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

// Ningún par de taladros de la misma zona en el mismo lugar.
void expect_separated(const hd::FaceLayout& lay) {
    for (std::size_t i = 0; i < lay.holes.size(); ++i)
        for (std::size_t j = i + 1; j < lay.holes.size(); ++j)
            if (lay.holes[i].zone == lay.holes[j].zone)
                EXPECT_GT(std::hypot(lay.holes[i].x - lay.holes[j].x, lay.holes[i].y - lay.holes[j].y), 1e-3)
                    << lay.holes[i].id << " " << lay.holes[j].id;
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

// N1: bóveda rebajada, un solo arco por los dos topes de hastial y la clave, R = (A²/4 + f²) / (2f).
TEST(HeadingSection, SegmentalAreaMatchesFormula) {
    for (double f : {0.5, 1.2}) {
        const double a = 4.5, h = 4.5, r = (a * a / 4 + f * f) / (2 * f);
        const auto poly = hd::section(a, h, NAN, hd::Shape::Segmental, 0.005, f);
        const double segment = r * r * std::acos((r - f) / r) - (r - f) * std::sqrt(2 * r * f - f * f);
        expect_rel(hd::polygon_area_m2(poly), a * (h - f) + segment, 1e-4);
        EXPECT_DOUBLE_EQ(poly[2].x, a / 2);  // hastiales de h − f
        EXPECT_DOUBLE_EQ(poly[2].y, h - f);
        EXPECT_DOUBLE_EQ(poly.back().x, -a / 2);
        EXPECT_DOUBLE_EQ(poly.back().y, h - f);
        double top = 0;
        for (const auto& q : poly) top = std::max(top, q.y);
        EXPECT_NEAR(top, h, 1e-12);  // la clave, en el eje
    }
    // La sección de HJ (Fig. 1, p. 2): 4,5 m de ancho, hastiales de 4,0 m y flecha de 0,5 m, unos 19,5 m2.
    EXPECT_NEAR(hd::polygon_area_m2(hd::section(4.5, 4.5, NAN, hd::Shape::Segmental, 0.005, 0.5)), 19.51, 0.01);
}

TEST(HeadingSection, SegmentalWithHalfWidthRiseIsTheSemicircle) {
    const auto s = hd::section(4.5, 4.0, NAN, hd::Shape::Segmental, 0.05, 2.25);
    const auto c = hd::section(4.5, 4.0, 2.25, hd::Shape::Arched);
    ASSERT_EQ(s.size(), c.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        EXPECT_NEAR(s[i].x, c[i].x, 1e-12) << i;
        EXPECT_NEAR(s[i].y, c[i].y, 1e-12) << i;
    }
}

TEST(HeadingSection, BadRiseThrows) {
    for (double f : {0.0, -0.1, 2.3, double(NAN)})
        expect_throws_with([f] { hd::section(4.5, 4.5, NAN, hd::Shape::Segmental, 0.05, f); }, "rise_m");
    expect_throws_with([] { hd::section(4.5, 2.0, NAN, hd::Shape::Segmental, 0.05, 2.0); }, "rise_m");  // = alto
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
    expect_separated(lay);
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
        expect_separated(lay);
    }
}

TEST(HeadingLayout, ContourRdIsHalfTheLargerStraightGap) {
    for (auto shape : {hd::Shape::Arched, hd::Shape::Rectangular}) {
        const auto poly = hd::section(4.5, 4.0, 2.25, shape);
        auto p = paper_params();
        auto contour = of_zone(hd::layout(poly, p), Zone::Contour);
        // Orden sobre la cadena: ángulo visto desde (0; 0,5), bajo los extremos del contorno (y = 0,7).
        std::sort(contour.begin(), contour.end(), [](const auto& a, const auto& b) {
            return std::atan2(a.y - 0.5, a.x) < std::atan2(b.y - 0.5, b.x);
        });
        const auto d = [](const hd::FaceHole& a, const hd::FaceHole& b) { return std::hypot(a.x - b.x, a.y - b.y); };
        std::vector<double> gaps;
        for (std::size_t i = 0; i < contour.size(); ++i) {
            const double g = std::max(i > 0 ? d(contour[i - 1], contour[i]) : 0.0,
                                      i + 1 < contour.size() ? d(contour[i], contour[i + 1]) : 0.0);
            EXPECT_NEAR(contour[i].rd_m, g / 2, 1e-9) << contour[i].id;
            gaps.push_back(g);
        }
        if (shape == hd::Shape::Rectangular) {  // esquina del techo a 90°: rd = la mitad del mayor lado recto vecino
            const auto corner = std::find_if(contour.begin(), contour.end(),
                                             [](const auto& h) { return std::hypot(h.x - 2.25, h.y - 4.0) < 1e-9; });
            ASSERT_NE(corner, contour.end());
            const auto k = corner - contour.begin();
            EXPECT_NEAR(corner->rd_m, std::max(d(contour[k - 1], *corner), d(*corner, contour[k + 1])) / 2, 1e-12);
        }
        // contour_over_ids: los de distancia recta mayor que contour_spacing_m.
        auto sorted = gaps;
        std::sort(sorted.begin(), sorted.end());
        p.contour_spacing_m = (sorted.front() + sorted.back()) / 2;
        const auto lay = hd::layout(poly, p);
        std::vector<int> expected;
        for (const auto& h : of_zone(lay, Zone::Contour))
            if (2 * h.rd_m > p.contour_spacing_m) expected.push_back(h.id);
        EXPECT_EQ(lay.contour_over_ids, expected);
        EXPECT_FALSE(expected.empty());
    }
}

TEST(HeadingLayout, NearlyFlatFloorStillWorks) {
    const double scale = 4.5;
    const std::vector<Point> poly{{-2.25, 0}, {2.25, 1e-7 * scale}, {2.25, 4}, {-2.25, 4}};  // a mano: 1e-7·escala
    const auto lay = hd::layout(poly, paper_params());
    EXPECT_EQ(of_zone(lay, Zone::Lifter).size(), 5u);
}

// M3: piso con tolerancia max(1e-6·escala, 5 mm). Inclinado 2 mm pasa y los arrastres van a la y mínima; un piso de
// tres vértices a ±2 mm es un solo piso de esquina a esquina; inclinado 2 cm se sigue rechazando.
TEST(HeadingLayout, FloorToleranceIsFiveMillimetres) {
    for (double tilt : {0.002, -0.002}) {
        const std::vector<Point> poly{{-2.25, 0}, {2.25, tilt}, {2.25, 4}, {-2.25, 4}};
        const auto lifters = of_zone(hd::layout(poly, paper_params()), Zone::Lifter);
        ASSERT_EQ(lifters.size(), 5u) << tilt;
        for (const auto& h : lifters) EXPECT_DOUBLE_EQ(h.y, std::min(0.0, tilt)) << tilt;
    }
    const std::vector<Point> three{{-2.25, 0}, {0.0, 0.002}, {2.25, 0.001}, {2.25, 4}, {-2.25, 4}};
    const auto lifters = of_zone(hd::layout(three, paper_params()), Zone::Lifter);
    ASSERT_EQ(lifters.size(), 5u);
    EXPECT_NEAR(lifters.front().x, -2.25, 1e-12);
    EXPECT_NEAR(lifters.back().x, 2.25, 1e-12);
    const std::vector<Point> tilted{{-2.25, 0}, {2.25, 0.02}, {2.25, 4}, {-2.25, 4}};
    expect_throws_with([&] { hd::layout(tilted, paper_params()); }, "horizontal floor");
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
    // Piso igual a 2·Rd: la curva se doblaría sobre sí misma.
    expect_throws_with([&] { hd::layout(hd::section(1.0, 4.0, NAN, hd::Shape::Rectangular), p); },
                       "the section is too small for buffer_rd_m");
    // Techo a 1 m: la curva del buffer (y = 0,5) queda bajo lifter_rd_m = 0,7 y desaparece.
    expect_throws_with([&] { hd::layout(hd::section(4.5, 1.0, NAN, hd::Shape::Rectangular), p); },
                       "the section is too small for buffer_rd_m");
}

// I3: un contorno en mm o una red de ayudas demasiado fina se rechazan antes de armar la grilla, sin colgarse.
TEST(HeadingLayout, OversizedOutlineOrGridThrows) {
    const auto p = paper_params();
    expect_throws_with([&] { hd::layout(hd::section(60.0, 3.5, NAN, hd::Shape::Rectangular), p); },
                       "check units (mm vs m?)");
    expect_throws_with([&] { hd::layout(hd::section(3.5, 60.0, NAN, hd::Shape::Rectangular), p); },
                       "check units (mm vs m?)");
    EXPECT_NO_THROW(hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p));
    auto fine = p;
    fine.stoping_rd_m = 1e-4;  // red de √3·Rd × 1,5·Rd: unos 7e8 puntos en 18 m2
    expect_throws_with([&] { hd::layout(hd::section(4.5, 4.0, NAN, hd::Shape::Rectangular), fine); },
                       "too fine a grid");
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
        const auto any = [&](auto f) { return std::any_of(buffer.begin(), buffer.end(), f); };
        EXPECT_EQ(any([](const auto& h) { return h.x > 2.5; }), rd < 0.5) << rd;  // entra en la hornacina o no
        // La curva entera, no un pedazo: buffer en el techo, en el hastial izquierdo y en los dos extremos bajos.
        EXPECT_TRUE(any([&](const auto& h) { return std::fabs(h.y - (4 - rd)) < 1e-6; })) << rd;
        EXPECT_TRUE(any([&](const auto& h) { return std::fabs(h.x - (-2.5 + rd)) < 1e-6 && h.y > 1.5; })) << rd;
        EXPECT_TRUE(any([](const auto& h) { return h.x < 0 && std::fabs(h.y - 0.7) < 1e-6; })) << rd;
        EXPECT_TRUE(any([](const auto& h) { return h.x > 0 && std::fabs(h.y - 0.7) < 1e-6; })) << rd;
        // Longitud de la curva ~ 2·(4 − rd − 0,7) + (5 − 2·rd) más la hornacina: >= L/S taladros.
        EXPECT_GE(double(buffer.size()), (2 * (4 - rd - 0.7) + 5 - 2 * rd) / p.buffer_spacing_m) << rd;
        for (const auto& h : of_zone(lay, Zone::Contour)) EXPECT_LT(h.rd_m, 1.0) << rd << " " << h.id;
        for (const auto& h : of_zone(lay, Zone::Stoping)) EXPECT_GE(chain_distance(poly, h.x, h.y), 0.5 - 1e-9) << rd;
        EXPECT_GE(lay.coverage, 0.999) << rd;
        EXPECT_FALSE(lay.fill_cap_hit) << rd;
        expect_separated(lay);
    }
}

namespace {
// Sección de prueba semicircular de 4,5 × 4,0 m con arranque: buffer 0,5 / 0,7; arrastres 0,7 / 1,0; ayudas 0,5;
// arranque en (0; 1,4).
hd::LayoutParams paper_with_cut() {
    hd::LayoutParams p{0.5, 0.7, 0.7, 1.0, 0.5};
    p.cut = hd::Cut{{0.0, 1.4}, 102.0, {0.3, 0.55, 0.9, 1.4}};
    return p;
}
}  // namespace

TEST(HeadingLayout, CutGeometry) {
    const auto p = paper_with_cut();
    const auto lay = hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p);
    const auto cut = of_zone(lay, Zone::Cut);
    ASSERT_EQ(cut.size(), 16u);
    for (const auto& h : cut) {
        ASSERT_GE(h.square, 0);
        ASSERT_LT(h.square, 4);
        const double a = p.cut->squares_m[h.square];
        EXPECT_NEAR(std::hypot(h.x - 0.0, h.y - 1.4), a / std::sqrt(2.0), 1e-9) << h.id;
        EXPECT_NEAR(h.rd_m, std::min(a / std::sqrt(2.0), p.stoping_rd_m), 1e-12);  // R11
        EXPECT_TRUE(h.charged);
        // Cuadrado 0 con lados paralelos a los ejes (esquinas a 45° + k·90°); cada uno girado 45° más.
        const double ang = std::atan2(h.y - 1.4, h.x) - std::numbers::pi / 4 * (1 + h.square);
        EXPECT_NEAR(std::remainder(ang, std::numbers::pi / 2), 0.0, 1e-9) << h.id;
    }
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(std::count_if(cut.begin(), cut.end(), [&](const auto& h) { return h.square == i; }), 4) << i;
    const auto relief = of_zone(lay, Zone::Relief);
    ASSERT_EQ(relief.size(), 1u);
    EXPECT_NEAR(relief[0].x, 0.0, 1e-12);
    EXPECT_NEAR(relief[0].y, 1.4, 1e-12);
    EXPECT_EQ(relief[0].rd_m, 0.0);
    EXPECT_FALSE(relief[0].charged);
    EXPECT_EQ(lay.holes.front().zone, Zone::Relief);
}

TEST(HeadingLayout, SquaresMustGrow) {
    auto p = paper_with_cut();
    p.cut->squares_m = {0.5, 0.4};
    expect_throws_with([&] { hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p); }, "squares_m");
}

TEST(HeadingLayout, CutOutsideThrows) {
    auto p = paper_with_cut();
    p.cut->center = {-2.25 + 0.2, 1.4};  // a 0,2 m del hastial izquierdo: el cuadrado 1 (a/√2 = 0,39) se sale
    expect_throws_with([&] { hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p); },
                       "the cut square 1 does not fit in the section");
}

TEST(HeadingLayout, CutCenterOutsideANonConvexOutlineThrows) {
    // A 0,1 m slot from the left wall reaches the center; the corners of a 0,3 m square stay inside the section.
    const std::vector<Point> slot{{-2.25, 0}, {2.25, 0}, {2.25, 4}, {-2.25, 4}, {-2.25, 1.45}, {0.05, 1.45},
                                  {0.05, 1.35}, {-2.25, 1.35}};
    auto p = paper_with_cut();
    p.cut->squares_m = {0.3};
    expect_throws_with([&] { hd::layout(slot, p); }, "center is outside the outline");
}

TEST(HeadingLayout, PaperDriftIsFullyCovered) {
    const auto poly = hd::section(4.5, 4.0, 2.25, hd::Shape::Arched);
    const auto lay = hd::layout(poly, paper_with_cut());
    EXPECT_GE(lay.coverage, 0.999);
    EXPECT_FALSE(lay.fill_cap_hit);
    const auto c = hd::coverage(poly, lay.holes, 0.02);
    EXPECT_DOUBLE_EQ(c.fraction, lay.coverage);
    EXPECT_EQ(c.uncovered.size(), lay.uncovered.size());
    EXPECT_FALSE(of_zone(lay, Zone::Stoping).empty());
    for (std::size_t i = 0; i < lay.holes.size(); ++i) EXPECT_EQ(lay.holes[i].id, int(i) + 1);
    for (std::size_t i = 0; i + 1 < lay.holes.size(); ++i)
        EXPECT_LE(int(lay.holes[i].zone), int(lay.holes[i + 1].zone));
    for (const auto& h : lay.holes) EXPECT_TRUE(inside_or_on(poly, h.x, h.y)) << h.id;
    expect_separated(lay);
    // R11: el arranque no cubre más que una ayuda, así que el relleno tiene trabajo; esas ayudas van marcadas.
    const auto stoping = of_zone(lay, Zone::Stoping);
    const auto fills = std::count_if(lay.holes.begin(), lay.holes.end(), [](const auto& h) { return h.fill; });
    EXPECT_GE(fills, 1);
    EXPECT_LT(fills, static_cast<std::ptrdiff_t>(stoping.size()));  // también hay ayudas de la red
    for (const auto& h : lay.holes)
        if (h.fill) EXPECT_EQ(h.zone, Zone::Stoping) << h.id;
}

TEST(HeadingLayout, StopingKeepsAwayFromWalls) {
    for (auto shape : {hd::Shape::Arched, hd::Shape::Rectangular}) {
        const auto poly = hd::section(4.5, 4.0, 2.25, shape);
        const auto p = paper_with_cut();
        const auto lay = hd::layout(poly, p);
        const auto stoping = of_zone(lay, Zone::Stoping);
        ASSERT_FALSE(stoping.empty());
        for (const auto& h : stoping) {
            EXPECT_GE(chain_distance(poly, h.x, h.y), p.stoping_rd_m - 1e-9) << h.id << (h.fill ? " fill" : "");
            EXPECT_DOUBLE_EQ(h.rd_m, p.stoping_rd_m);
            EXPECT_TRUE(h.charged);
            EXPECT_EQ(h.square, -1);
        }
    }
}

TEST(HeadingLayout, NoCutStillCovered) {
    auto p = paper_with_cut();
    p.cut.reset();
    const auto lay = hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p);
    EXPECT_TRUE(of_zone(lay, Zone::Cut).empty());
    EXPECT_TRUE(of_zone(lay, Zone::Relief).empty());
    EXPECT_FALSE(of_zone(lay, Zone::Stoping).empty());
    EXPECT_GE(lay.coverage, 0.999);
    EXPECT_FALSE(lay.fill_cap_hit);
}

TEST(HeadingLayout, FillCapReported) {
    auto p = paper_with_cut();
    p.stoping_rd_m = 2.0;
    p.fill_cap = 0;
    const auto lay = hd::layout(hd::section(4.5, 4.0, 2.25, hd::Shape::Arched), p);
    EXPECT_TRUE(lay.fill_cap_hit);
    EXPECT_LT(lay.coverage, 1.0);
    EXPECT_TRUE(std::none_of(lay.holes.begin(), lay.holes.end(), [](const auto& h) { return h.fill; }));
}

// C1: las ayudas (red y relleno) no se enciman a otro taladro: cada par con una ayuda dista >= 0,5·el menor Rd del par.
// El alivio queda fuera (rd = 0). Los pares del arranque con el perímetro son geometría del usuario (aviso en Python).
TEST(HeadingLayout, StopingKeepsHalfRdFromEveryHole) {
    struct Case {
        double w, h, rd;
        hd::Shape shape;
        double cy;
        std::vector<double> squares;
        double buffer_rd, buffer_spacing;
    };
    const std::vector<double> sweep_cut{0.25, 0.45, 0.75, 1.1}, cut44{0.3, 0.55, 0.9, 1.4};
    const std::vector<Case> cases{
        {3.5, 3.5, 0.45, hd::Shape::Arched, 1.3, sweep_cut, 0.45, 0.63},       // √3·Rd = 0,779 frente a a/√2 = 0,778
        {3.5, 3.0, 0.35, hd::Shape::Rectangular, 1.3, sweep_cut, 0.35, 0.49},
        {3.0, 3.0, 0.7, hd::Shape::Rectangular, 1.3, sweep_cut, 0.7, 0.98},    // relleno junto al buffer
        {4.5, 4.0, 0.2, hd::Shape::Arched, 1.4, cut44, 0.5, 0.7},              // ayudas chicas junto al arranque
        {4.5, 4.0, 0.5, hd::Shape::Arched, 1.6, cut44, 1.5, 2.0},              // rellenos encimados entre sí
    };
    for (const auto& c : cases) {
        hd::LayoutParams p{c.buffer_rd, c.buffer_spacing, 0.7, 1.1, c.rd};
        p.cut = hd::Cut{{0.0, c.cy}, 102.0, c.squares};
        const auto lay = hd::layout(hd::section(c.w, c.h, c.w / 2, c.shape), p);
        for (const auto& a : lay.holes)
            for (const auto& b : lay.holes) {
                if (a.id >= b.id || a.zone == Zone::Relief || b.zone == Zone::Relief) continue;
                if (a.zone != Zone::Stoping && b.zone != Zone::Stoping) continue;
                EXPECT_GE(std::hypot(a.x - b.x, a.y - b.y), 0.5 * std::min(a.rd_m, b.rd_m) - 1e-9)
                    << c.w << "x" << c.h << " rd " << c.rd << ": " << a.id << " " << b.id;
            }
    }
}

// R12: con un Rd de ayudas chico, los círculos topados del arranque dejan huecos falsos dentro del último cuadrado.
TEST(HeadingLayout, SmallStopingRdLeavesNoGapInsideLastSquare) {
    auto p = paper_with_cut();
    p.stoping_rd_m = 0.3;
    const auto poly = hd::section(4.5, 4.0, 2.25, hd::Shape::Arched);
    const auto lay = hd::layout(poly, p);
    EXPECT_GE(lay.coverage, 0.999);
    ASSERT_EQ(lay.cut_square.size(), 4u);
    for (const auto& u : lay.uncovered) EXPECT_FALSE(hd::detail::inside(lay.cut_square, u.x, u.y));
    const auto c = hd::coverage(poly, lay.holes, 0.02, lay.cut_square);
    EXPECT_DOUBLE_EQ(c.fraction, lay.coverage);
    EXPECT_LT(hd::coverage(poly, lay.holes, 0.02).fraction, c.fraction);
}

// 0.3.1: ayudas en filas paralelas al buffer. Cubren, quedan lejos de las paredes y separadas, y necesitan menos
// relleno que la red triangular en la galería del artículo (bóveda rebajada).
TEST(HeadingLayout, StopingRowsCoverWithLessFill) {
    const auto poly = hd::section(4.5, 4.5, 2.25, hd::Shape::Segmental, 0.05, 0.5);
    auto p = paper_with_cut();
    const auto grid = hd::layout(poly, p);
    p.stoping_rows = true;
    const auto rows = hd::layout(poly, p);
    EXPECT_GE(rows.coverage, 0.999);
    EXPECT_FALSE(rows.fill_cap_hit);
    expect_separated(rows);
    const auto fills = [](const hd::FaceLayout& l) {
        return std::count_if(l.holes.begin(), l.holes.end(), [](const auto& h) { return h.fill; });
    };
    EXPECT_LT(fills(rows), fills(grid));
    const auto stoping = of_zone(rows, Zone::Stoping);
    ASSERT_GT(stoping.size(), static_cast<std::size_t>(fills(rows)));  // hay ayudas de las filas, no solo relleno
    for (const auto& h : stoping) EXPECT_GE(chain_distance(poly, h.x, h.y), p.stoping_rd_m - 1e-6) << h.id;
}

// R10: el empuje desde la pared se repite (en una hornacina, alejarse de un lado acerca al otro) y, donde ningún lugar
// a >= Rd de todas las paredes sirve, el punto queda sin cubrir sin que se agote fill_cap.
TEST(HeadingLayout, FillPushRepeatsAndLeavesUncoveredWhatNoHoleCanReach) {
    const std::vector<Point> poly{{-2.5, 0}, {2.5, 0},   {2.5, 1},   {2.8, 1},
                                  {2.8, 1.4}, {2.5, 1.4}, {2.5, 4}, {-2.5, 4}};
    const hd::LayoutParams p{0.5, 0.7, 0.7, 1.2, 0.3};
    const auto lay = hd::layout(poly, p);
    for (const auto& h : lay.holes)
        if (h.fill) EXPECT_GE(chain_distance(poly, h.x, h.y), p.stoping_rd_m - 1e-9) << h.id;
    // En la boca de la hornacina (alto 0,4): a Rd de sus dos esquinas. Un solo empuje no llega a este sitio.
    const double x = 2.5 - std::sqrt(0.3 * 0.3 - 0.2 * 0.2);
    EXPECT_TRUE(std::any_of(lay.holes.begin(), lay.holes.end(),
                            [&](const auto& h) { return h.fill && std::hypot(h.x - x, h.y - 1.2) < 1e-3; }));
    EXPECT_FALSE(lay.uncovered.empty());
    EXPECT_LT(lay.coverage, 1.0);
    EXPECT_FALSE(lay.fill_cap_hit);
}

// Arranque a 15 cm del piso: el empuje de un hueco del piso caería dentro del último cuadrado; se rechaza.
TEST(HeadingLayout, FillNeverEntersTheLastSquare) {
    hd::LayoutParams p{0.4, 0.6, 0.15, 0.3, 0.3};
    p.cut = hd::Cut{{0.3, 0.65}, 102.0, {1.0}};
    const auto lay = hd::layout(hd::section(2.0, 4.0, NAN, hd::Shape::Rectangular), p);
    for (const auto& h : lay.holes)
        if (h.fill) EXPECT_GT(std::max(std::fabs(h.x - 0.3), std::fabs(h.y - 0.65)), 0.5) << h.id;
    EXPECT_FALSE(lay.uncovered.empty());
    EXPECT_FALSE(lay.fill_cap_hit);
}
