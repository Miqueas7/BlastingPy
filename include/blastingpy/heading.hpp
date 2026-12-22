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

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blastingpy/method_info.hpp"
#include "blastingpy/pattern.hpp"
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

inline MethodInfo detonation_pressure_info() {
    return {"HJ2008-detonation-pressure", Verification::Primary, "Hustrulid & Johnson (2008), NIOSH, PDF p. 7, eq. 1"};
}
inline MethodInfo explosion_pressure_info() {
    return {"HJ2008-explosion-pressure", Verification::Primary, "Hustrulid & Johnson (2008), NIOSH, PDF p. 7, eq. 3"};
}
inline MethodInfo contour_spacing_info() {
    return {"HJ2008-contour-spacing", Verification::Primary, "Hustrulid & Johnson (2008), NIOSH, PDF p. 14, eq. 27-28"};
}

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

/*
 * ============================================================================================================
 * Geometría del frente: section(), polygon_area_m2(), coverage(), layout(). Ninguna fuente da un algoritmo; son
 * decisiones de diseño (§4.5-4.6 del diseño del frente subterráneo, 15-dic-2026), no fórmulas:
 * - Polígono normalizado: sin el último punto si repite el primero, sin vértices repetidos ni colineales (un piso
 *   partido en dos tramos es un solo lado) y antihorario. Piso = el lado horizontal (|Δy| <= 1e-6·escala) en la y
 *   mínima; la cadena perimetral va de la esquina derecha del piso, subiendo, hasta la izquierda.
 * - Curva del buffer (paralela hacia adentro a buffer_rd_m de la cadena). Se arma la curva «cruda»: cada lado
 *   desplazado, con el punto de inglete en las esquinas salientes y un arco alrededor del vértice en las entrantes y
 *   en los dos extremos de la cadena. Luego se queda lo que dista >= Rd de TODA la cadena y está a y >= lifter_rd_m;
 *   los bordes de lo que se queda se ubican por bisección en el parámetro de cada pieza (en los arcos, el ángulo, así
 *   el cruce es exacto también sobre un arco). Eso quita los lazos de los polígonos no convexos sin
 *   calcular intersecciones. Los tramos que quedan se encadenan si uno empieza donde termina otro y se
 *   queda la cadena más larga; un trozo suelto (una isla en una hornacina de boca angosta) se descarta y la cobertura
 *   lo deja ver.
 *   shortcut: el muestreo es cada Rd/20 en lados y 1e-3 rad en arcos; una franja válida o inválida más corta que eso
 *   se pierde. Bajar el paso si aparecen secciones con detalles menores que Rd/20.
 * - Contorno: frente al punto medio de cada par de buffer, en los extremos del buffer y en cada esquina saliente de la
 *   cadena que gira >= 45° (en la sección rectangular, las dos del techo); las proyecciones repetidas se juntan. rd = la
 *   mitad de la mayor distancia en línea recta a sus vecinos (ordenados sobre la cadena).
 * - Arranque: cuadrángulo i de lado a_i (estrictamente creciente), girado i·45°; alivio en el centro con rd = 0 y
 *   sin carga. Un taladro fuera del polígono lanza. rd = min(a_i/√2, Rd de las ayudas) (fallo R11): todos los
 *   taladros cargados tienen el mismo diámetro, así que el alcance de uno del arranque es del orden del Rd de las
 *   ayudas; a_i/√2 lo exagera y la cobertura daría por cubierta roca que no lo está.
 * - Ayudas: red triangular de lado √3·Rd desde el centro del arranque (sin arranque, el centroide); se queda el punto
 *   dentro del polígono, a >= Rd de la cadena, fuera de los círculos de arranque, buffer, contorno y arrastres y fuera
 *   del último cuadrado, borde incluido (ahí están sus esquinas). Relleno: en el punto sin cubrir más lejano de todo
 *   taladro, empujado sobre la normal a Rd de la cadena si está más cerca, hasta fill_cap. Un punto que ninguna ayuda
 *   válida cubre (rincón de una hornacina), cuya ayuda caería dentro del último cuadrado del arranque o a menos de
 *   0,5·Rd de otro taladro queda sin cubrir, y la cobertura lo muestra.
 * - Ayudas en filas (stoping_rows, 0.3.1): en vez de la red, filas sobre la curva del buffer llevada más adentro (la
 *   primera donde se tocan las cuerdas de los círculos del buffer y de las ayudas, las demás cada 1,5·Rd), con paso
 *   ≤ √3·Rd y medio paso corrido en las impares; mismos filtros que la red y el mismo relleno después.
 * Todo se calcula relativo a la esquina izquierda del piso para no perder precisión con UTM.
 */
enum class Shape { Arched, Rectangular, Segmental };
enum class Zone { Relief, Cut, Stoping, Buffer, Contour, Lifter };
// square: índice del cuadrángulo del arranque, −1 fuera del arranque.
struct FaceHole {
    int id;
    Zone zone;
    int square;
    double x, y, rd_m;
    bool charged, fill;
};
struct Coverage {
    double fraction, uncovered_m2;
    std::vector<pattern::Point> uncovered;
};
// Arranque: cuadrángulo i = cuadrado de lado squares_m[i] centrado en center, girado i·45° (el 0, paralelo a los ejes).
struct Cut {
    pattern::Point center;
    double relief_diameter_mm;
    std::vector<double> squares_m;
};
struct LayoutParams {
    double buffer_rd_m, buffer_spacing_m, lifter_rd_m, lifter_spacing_m, stoping_rd_m;
    double contour_spacing_m = validation::unset;
    std::optional<Cut> cut;
    int fill_cap = 100;  // tope de ayudas de relleno
    bool stoping_rows = false;  // ayudas en filas paralelas al buffer (0.3.1) en vez de la red triangular
};
struct FaceLayout {
    std::vector<FaceHole> holes;
    double area_m2, coverage, uncovered_m2;
    std::vector<int> contour_over_ids;
    bool fill_cap_hit;
    std::vector<pattern::Point> uncovered;
    std::vector<pattern::Point> cut_square;  // últimas esquinas del arranque (4), vacío sin arranque
};

/// Piso en y = 0, eje en x = 0, antihorario, abierto. Bóveda (Arched): dos cuartos de círculo de radio r unidos por un
/// tramo recto (r = ancho/2 da semicírculo). Rebajada (Segmental): hastiales de height_m − rise_m y un solo arco por
/// sus topes y la clave (0, height_m), de radio R = (ancho²/4 + rise²)/(2·rise); rise = ancho/2 da el semicírculo.
/// crown_radius_m solo cuenta en la bóveda y rise_m solo en la rebajada.
inline std::vector<pattern::Point> section(double width_m, double height_m, double crown_radius_m, Shape shape,
                                           double resolution_m = 0.05, double rise_m = validation::unset) {
    validation::require_positive(width_m, "width_m");
    validation::require_positive(height_m, "height_m");
    validation::require_positive(resolution_m, "resolution_m");
    const double w = width_m / 2, h = height_m, r = crown_radius_m;
    if (shape == Shape::Rectangular) return {{-w, 0}, {w, 0}, {w, h}, {-w, h}};
    if (shape == Shape::Segmental) {
        const double f = rise_m;
        validation::require_positive(f, "rise_m");
        validation::require(2 * f <= width_m, "rise_m", "must not exceed width_m / 2 (that is the semicircle)", f);
        validation::require(f < height_m, "rise_m", "must be less than height_m (the walls would vanish)", f);
        const double big_r = (w * w + f * f) / (2 * f), a0 = std::atan2(big_r - f, w);
        // n cuerdas por mitad, como los dos cuartos de la bóveda: con rise = ancho/2 da los mismos puntos.
        const int n =
            std::max(1, static_cast<int>(std::ceil((std::numbers::pi / 2 - a0) * big_r / resolution_m)));
        std::vector<pattern::Point> out{{-w, 0}, {w, 0}, {w, h - f}};
        for (int k = 1; k < 2 * n; ++k) {
            const double a = a0 + (std::numbers::pi - 2 * a0) * k / (2 * n);
            out.push_back({big_r * std::cos(a), h - big_r + big_r * std::sin(a)});
        }
        out.push_back({-w, h - f});
        return out;
    }
    validation::require_positive(r, "crown_radius_m");
    validation::require(2 * r <= width_m, "crown_radius_m", "must not exceed width_m / 2", r);
    validation::require(r <= height_m, "crown_radius_m", "must not exceed height_m", r);
    std::vector<pattern::Point> out{{-w, 0}, {w, 0}};
    const auto add = [&](double x, double y) {
        if (std::hypot(x - out.back().x, y - out.back().y) > 1e-12 * width_m) out.push_back({x, y});
    };
    add(w, h - r);
    const int n = std::max(1, static_cast<int>(std::ceil(std::numbers::pi / 2 * r / resolution_m)));
    for (int q = 0; q < 2; ++q) {
        const double cx = q == 0 ? w - r : r - w;
        for (int k = 0; k <= n; ++k) {
            const double a = std::numbers::pi / 2 * (q + double(k) / n);
            add(cx + r * std::cos(a), h - r + r * std::sin(a));
        }
    }
    if (std::hypot(out.back().x - out.front().x, out.back().y - out.front().y) <= 1e-12 * width_m) out.pop_back();
    return out;
}

namespace detail {
using pattern::Point;

// Doble del área con signo, relativa al primer vértice (precisión con UTM).
inline double signed_area2(const std::vector<Point>& p) {
    double a2 = 0;
    for (std::size_t i = 1; i + 1 < p.size(); ++i)
        a2 += (p[i].x - p[0].x) * (p[i + 1].y - p[0].y) - (p[i + 1].x - p[0].x) * (p[i].y - p[0].y);
    return a2;
}

inline std::vector<Point> normalized(const std::vector<Point>& outline) {
    std::vector<Point> poly;
    for (const auto& p : outline) {
        validation::require_finite(p.x, "outline x");
        validation::require_finite(p.y, "outline y");
        if (poly.empty() || p.x != poly.back().x || p.y != poly.back().y) poly.push_back(p);
    }
    if (poly.size() > 1 && poly.front().x == poly.back().x && poly.front().y == poly.back().y) poly.pop_back();
    // Vértices colineales en un lado recto (sin = 1e-9 y el lado sigue de frente): se quitan.
    for (bool again = true; again && poly.size() > 3;) {
        again = false;
        for (std::size_t i = 0; i < poly.size() && poly.size() > 3; ++i) {
            const auto& a = poly[(i + poly.size() - 1) % poly.size()];
            const auto& b = poly[i];
            const auto& c = poly[(i + 1) % poly.size()];
            const double ux = b.x - a.x, uy = b.y - a.y, vx = c.x - b.x, vy = c.y - b.y;
            if (std::fabs(ux * vy - uy * vx) <= 1e-9 * std::hypot(ux, uy) * std::hypot(vx, vy) &&
                ux * vx + uy * vy > 0) {
                poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
                again = true;
            }
        }
    }
    validation::require(poly.size() >= 3, "outline", "must have at least 3 vertices", double(poly.size()));
    const double a2 = signed_area2(poly);
    validation::require(a2 != 0, "outline", "must enclose a non-zero area (area in m2)", a2 / 2);
    if (a2 < 0) std::reverse(poly.begin(), poly.end());
    return poly;
}

inline bool inside(const std::vector<Point>& p, double x, double y) {
    bool in = false;
    for (std::size_t i = 0, j = p.size() - 1; i < p.size(); j = i++)
        if ((p[i].y > y) != (p[j].y > y) && x < p[j].x + (y - p[j].y) * (p[i].x - p[j].x) / (p[i].y - p[j].y))
            in = !in;
    return in;
}

// Polilínea con su longitud acumulada.
struct Polyline {
    std::vector<Point> p;
    std::vector<double> s;
};
inline Polyline polyline(const std::vector<Point>& pts, double min_step) {
    Polyline c;
    for (const auto& q : pts) {
        if (!c.p.empty()) {
            const double l = std::hypot(q.x - c.p.back().x, q.y - c.p.back().y);
            if (l <= min_step) continue;
            c.s.push_back(c.s.back() + l);
        } else {
            c.s.push_back(0);
        }
        c.p.push_back(q);
    }
    return c;
}
inline Point at(const Polyline& c, double s) {
    const auto k = std::clamp<std::ptrdiff_t>(std::upper_bound(c.s.begin(), c.s.end(), s) - c.s.begin(), 1,
                                              static_cast<std::ptrdiff_t>(c.p.size()) - 1);
    const double t = std::clamp((s - c.s[k - 1]) / (c.s[k] - c.s[k - 1]), 0.0, 1.0);
    return {c.p[k - 1].x + t * (c.p[k].x - c.p[k - 1].x), c.p[k - 1].y + t * (c.p[k].y - c.p[k - 1].y)};
}
// Punto de la polilínea más cercano a q y su posición (longitud acumulada).
inline std::pair<Point, double> nearest(const Polyline& c, Point q) {
    double best = INFINITY, s = 0;
    Point out{};
    for (std::size_t i = 0; i + 1 < c.p.size(); ++i) {
        const auto& a = c.p[i];
        const auto& b = c.p[i + 1];
        const double dx = b.x - a.x, dy = b.y - a.y;
        const double t = std::clamp(((q.x - a.x) * dx + (q.y - a.y) * dy) / (dx * dx + dy * dy), 0.0, 1.0);
        const Point m{a.x + t * dx, a.y + t * dy};
        const double d = std::hypot(q.x - m.x, q.y - m.y);
        if (d < best) {
            best = d;
            out = m;
            s = c.s[i] + t * (c.s[i + 1] - c.s[i]);
        }
    }
    return {out, s};
}

[[noreturn]] inline void too_small(double buffer_rd_m, const std::string& why) {
    validation::detail::fail("buffer_rd_m", "leaves no buffer curve: the section is too small for buffer_rd_m (" +
                                                why + ")",
                             buffer_rd_m);
}

// Curva del buffer (ver el bloque de arriba). chain en el marco local, piso en y = 0.
inline std::vector<Point> buffer_curve(const std::vector<Point>& chain, double d, double y_min, double scale) {
    const double tol = 1e-11 * scale;
    // Curva cruda continua, por piezas: recta (a → b) o arco de radio d alrededor de c, de a0 girando sweep horario.
    // Los arcos se evalúan exactos (no por cuerdas): así un cruce que cae sobre un arco se ubica exacto.
    struct Piece {
        bool arc;
        Point a, b, c;
        double a0, sweep;
    };
    std::vector<Piece> raw;
    Point cur{};
    const auto line_to = [&](Point q) {
        raw.push_back({false, cur, q, {}, 0, 0});
        cur = q;
    };
    const auto arc = [&](Point c, double a0, double sweep_cw) {
        raw.push_back({true, {}, {}, c, a0, sweep_cw});
        cur = {c.x + d * std::cos(a0 - sweep_cw), c.y + d * std::sin(a0 - sweep_cw)};
    };
    const std::size_t ne = chain.size() - 1;
    std::vector<Point> t(ne);
    for (std::size_t i = 0; i < ne; ++i) {
        const double l = std::hypot(chain[i + 1].x - chain[i].x, chain[i + 1].y - chain[i].y);
        t[i] = {(chain[i + 1].x - chain[i].x) / l, (chain[i + 1].y - chain[i].y) / l};
    }
    const auto angle_of_normal = [&](std::size_t i) { return std::atan2(t[i].x, -t[i].y); };  // n = (−ty, tx)
    const auto off = [&](Point b, std::size_t i) { return Point{b.x - d * t[i].y, b.y + d * t[i].x}; };
    arc(chain[0], angle_of_normal(0) + std::numbers::pi / 2, std::numbers::pi / 2);  // de −t a n
    for (std::size_t i = 1; i < ne; ++i) {
        const auto& b = chain[i];
        const double cr = t[i - 1].x * t[i].y - t[i - 1].y * t[i].x, dt = t[i - 1].x * t[i].x + t[i - 1].y * t[i].y;
        const double turn = std::atan2(cr, dt);
        if (turn > 0 && 1 + dt > 0.1) {  // saliente: inglete, a d de las dos rectas
            const double k = d / (1 + dt);
            line_to({b.x + k * (-t[i - 1].y - t[i].y), b.y + k * (t[i - 1].x + t[i].x)});
        } else if (turn > 0) {  // saliente en horquilla: el inglete se iría lejos; esa zona no vale de todos modos
            line_to(off(b, i - 1));
            line_to(off(b, i));
        } else {  // entrante (o recto): arco de n1 a n2
            line_to(off(b, i - 1));
            arc(b, angle_of_normal(i - 1), -turn);
        }
    }
    line_to(off(chain[ne], ne - 1));
    arc(chain[ne], angle_of_normal(ne - 1), std::numbers::pi / 2);  // de n a t
    const auto point = [&](const Piece& pc, double u) {
        if (!pc.arc) return Point{pc.a.x + (pc.b.x - pc.a.x) * u, pc.a.y + (pc.b.y - pc.a.y) * u};
        const double g = pc.a0 - pc.sweep * u;
        return Point{pc.c.x + d * std::cos(g), pc.c.y + d * std::sin(g)};
    };

    const auto ok = [&](Point q) {
        if (q.y < y_min - tol) return false;
        for (std::size_t i = 0; i < ne; ++i)
            if (pattern::detail::segment_distance(q.x, q.y, chain[i].x, chain[i].y, chain[i + 1].x, chain[i + 1].y) <
                d - tol)
                return false;
        return true;
    };
    std::vector<std::vector<Point>> runs;
    bool prev_ok = false;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const auto& pc = raw[i];
        const double len = pc.arc ? d * pc.sweep : std::hypot(pc.b.x - pc.a.x, pc.b.y - pc.a.y);
        const int m = std::max(1, static_cast<int>(std::ceil(pc.arc ? pc.sweep / 1e-3 : len / (d / 20))));
        if (i == 0) {
            prev_ok = ok(point(pc, 0));
            if (prev_ok) runs.push_back({point(pc, 0)});
        }
        for (int j = 1; j <= m; ++j) {
            const double u = double(j) / m;
            const Point q = point(pc, u);
            const bool q_ok = ok(q);
            if (q_ok != prev_ok) {  // borde por bisección en el parámetro de la pieza (en un arco, el ángulo)
                double good = q_ok ? u : double(j - 1) / m, bad = q_ok ? double(j - 1) / m : u;
                for (int it = 0; it < 60; ++it) {
                    const double mid = (good + bad) / 2;
                    (ok(point(pc, mid)) ? good : bad) = mid;
                }
                if (q_ok)
                    runs.push_back({point(pc, good)});
                else
                    runs.back().push_back(point(pc, good));
            }
            if (q_ok) runs.back().push_back(q);
            prev_ok = q_ok;
        }
    }
    if (runs.empty()) return {};
    // Encadenar: un tramo sigue a una cadena si empieza donde ella termina (el cruce de un lazo quitado). Se queda la
    // principal (la que une los dos extremos bajos, a y = y_min; si ninguna, la más larga); un trozo suelto en una
    // hornacina se descarta.
    std::vector<std::vector<Point>> chains;
    for (auto& r : runs) {
        const auto joins = [&](const std::vector<Point>& c) {
            return std::hypot(r.front().x - c.back().x, r.front().y - c.back().y) <= 1e-6 * scale;
        };
        const auto it = std::find_if(chains.begin(), chains.end(), joins);
        if (it == chains.end())
            chains.push_back(std::move(r));
        else
            it->insert(it->end(), r.begin() + 1, r.end());
    }
    const auto length = [](const std::vector<Point>& c) {
        double l = 0;
        for (std::size_t i = 0; i + 1 < c.size(); ++i) l += std::hypot(c[i + 1].x - c[i].x, c[i + 1].y - c[i].y);
        return l;
    };
    const auto score = [&](const std::vector<Point>& c) {
        const bool low_ends =
            std::fabs(c.front().y - y_min) <= 1e-6 * scale && std::fabs(c.back().y - y_min) <= 1e-6 * scale;
        return std::pair{low_ends, length(c)};
    };
    return *std::max_element(chains.begin(), chains.end(),
                             [&](const auto& a, const auto& b) { return score(a) < score(b); });
}
}  // namespace detail

inline double polygon_area_m2(const std::vector<pattern::Point>& outline) {
    return std::fabs(detail::signed_area2(outline)) / 2;
}

/// Grilla de paso resolution_m en la caja del polígono (centros de celda); cubierto = dentro de algún círculo con
/// rd > 0. uncovered_m2 = (1 − fraction)·área. Los puntos dentro del polígono opcional `covered` cuentan como cubiertos
/// (R12: el interior del último cuadrado del arranque rompe hacia el alivio aunque los círculos topados no lo cubran).
inline Coverage coverage(const std::vector<pattern::Point>& outline, const std::vector<FaceHole>& holes,
                         double resolution_m = 0.02, const std::vector<pattern::Point>& covered_area = {}) {
    validation::require_positive(resolution_m, "resolution_m");
    for (const auto& h : holes) {
        validation::require_finite(h.x, "holes x");
        validation::require_finite(h.y, "holes y");
        validation::require_non_negative(h.rd_m, "holes rd_m");
    }
    auto poly = detail::normalized(outline);
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;
    for (const auto& p : poly) {
        x0 = std::min(x0, p.x), y0 = std::min(y0, p.y), x1 = std::max(x1, p.x), y1 = std::max(y1, p.y);
    }
    for (auto& p : poly) p = {p.x - x0, p.y - y0};
    std::vector<pattern::Point> free_zone;
    for (const auto& p : covered_area) free_zone.push_back({p.x - x0, p.y - y0});
    const double nx = std::ceil((x1 - x0) / resolution_m), ny = std::ceil((y1 - y0) / resolution_m);
    if (nx * ny > 1e8)
        throw std::invalid_argument("Domain error [BlastingPy]: parameter 'resolution_m' gives too fine a grid: about " +
                                    validation::detail::num(nx * ny) +
                                    " points, over the limit of 100000000; check units (mm vs m?)");
    std::vector<FaceHole> circles;
    for (const auto& h : holes)
        if (h.rd_m > 0) circles.push_back({h.id, h.zone, h.square, h.x - x0, h.y - y0, h.rd_m, h.charged, h.fill});
    long long in = 0, covered = 0;
    Coverage out{0, 0, {}};
    for (long long i = 0; i < static_cast<long long>(nx); ++i)
        for (long long j = 0; j < static_cast<long long>(ny); ++j) {
            const double x = (i + 0.5) * resolution_m, y = (j + 0.5) * resolution_m;
            if (!detail::inside(poly, x, y)) continue;
            ++in;
            const bool hit = (free_zone.size() >= 3 && detail::inside(free_zone, x, y)) ||
                             std::any_of(circles.begin(), circles.end(), [&](const FaceHole& c) {
                                 return (x - c.x) * (x - c.x) + (y - c.y) * (y - c.y) <= c.rd_m * c.rd_m;
                             });
            if (hit)
                ++covered;
            else
                out.uncovered.push_back({x0 + x, y0 + y});
        }
    validation::require(in > 0, "resolution_m", "is too coarse: no grid point falls inside the outline", resolution_m);
    out.fraction = double(covered) / double(in);
    out.uncovered_m2 = (1 - out.fraction) * polygon_area_m2(poly);
    return out;
}

/// Alivio, arranque, ayudas (red y relleno), buffer, contorno y arrastres. Ids por zona y, dentro de cada una, por
/// ángulo antihorario desde +x alrededor del centroide (el arranque, por cuadrángulo y ángulo alrededor de su centro;
/// los arrastres, de izquierda a derecha). Un contorno de más de 50 m de ancho o alto (dibujado en mm) o una grilla de
/// más de 1e8 puntos (cobertura cada 0,02 m o red de ayudas) se rechaza antes de armarla.
inline FaceLayout layout(const std::vector<pattern::Point>& outline, const LayoutParams& p) {
    using pattern::Point;
    validation::require_positive(p.buffer_rd_m, "buffer_rd_m");
    validation::require_positive(p.buffer_spacing_m, "buffer_spacing_m");
    validation::require_positive(p.lifter_rd_m, "lifter_rd_m");
    validation::require_positive(p.lifter_spacing_m, "lifter_spacing_m");
    validation::require_positive(p.stoping_rd_m, "stoping_rd_m");
    if (!std::isnan(p.contour_spacing_m)) validation::require_positive(p.contour_spacing_m, "contour_spacing_m");
    validation::require(p.buffer_spacing_m <= 2 * p.buffer_rd_m, "buffer_spacing_m",
                        "must not exceed 2 * buffer_rd_m (the damage circles would not touch)", p.buffer_spacing_m);
    validation::require(p.lifter_spacing_m <= 2 * p.lifter_rd_m, "lifter_spacing_m",
                        "must not exceed 2 * lifter_rd_m (the damage circles would not touch)", p.lifter_spacing_m);
    validation::require(p.fill_cap >= 0, "fill_cap", "must not be negative", p.fill_cap);
    if (p.cut) {
        const auto& c = *p.cut;
        validation::require(std::isfinite(c.center.x), "cut", "center x must be a finite number", c.center.x);
        validation::require(std::isfinite(c.center.y), "cut", "center y must be a finite number", c.center.y);
        validation::require(c.relief_diameter_mm > 0, "cut", "relief_diameter_mm must be positive",
                            c.relief_diameter_mm);
        validation::require(!c.squares_m.empty(), "cut", "squares_m must have at least one square", 0);
        for (std::size_t i = 0; i < c.squares_m.size(); ++i) {
            validation::require(c.squares_m[i] > 0, "cut", "squares_m must be positive", c.squares_m[i]);
            if (i > 0)
                validation::require(c.squares_m[i] > c.squares_m[i - 1], "cut", "squares_m must be strictly increasing",
                                    c.squares_m[i]);
        }
    }

    const auto poly = detail::normalized(outline);
    const std::size_t n = poly.size();
    double ymin = INFINITY, x0 = INFINITY, x1 = -INFINITY, ymax = -INFINITY;
    for (const auto& q : poly) {
        ymin = std::min(ymin, q.y - poly[0].y), ymax = std::max(ymax, q.y - poly[0].y);
        x0 = std::min(x0, q.x - poly[0].x), x1 = std::max(x1, q.x - poly[0].x);
    }
    // Antes de cualquier grilla: un contorno en mm (o una red de ayudas diminuta) colgaría el cálculo (fallo I3).
    if (x1 - x0 > 50 || ymax - ymin > 50)
        throw std::invalid_argument("Domain error [BlastingPy]: parameter 'outline' is " + validation::detail::num(x1 - x0) +
                                    " m wide and " + validation::detail::num(ymax - ymin) +
                                    " m high, over the 50 m of any drift face; check units (mm vs m?)");
    const double box = (x1 - x0) * (ymax - ymin);
    for (const auto& [name, cell] : {std::pair<const char*, double>{"outline", 0.02 * 0.02},
                                     {"stoping_rd_m", std::sqrt(3.0) * 1.5 * p.stoping_rd_m * p.stoping_rd_m}})
        if (box / cell > 1e8)
            throw std::invalid_argument("Domain error [BlastingPy]: parameter '" + std::string(name) +
                                        "' gives too fine a grid: about " + validation::detail::num(box / cell) +
                                        " points, over the limit of 100000000; check units (mm vs m?)");
    const double scale = std::max(x1 - x0, ymax - ymin), tol = 1e-6 * scale;
    // Piso: vértices a <= max(1e-6·escala, 5 mm) de la y mínima (un piso digitalizado a mano pasa, fallo M3). Los
    // vértices seguidos que cumplen son un solo piso, de f (izquierda) a e (derecha).
    const double floor_tol = std::max(tol, 5e-3);
    const auto on_floor = [&](std::size_t i) { return std::fabs(poly[i % n].y - poly[0].y - ymin) <= floor_tol; };
    std::size_t f = n;
    for (std::size_t i = 0; i < n && f == n; ++i)
        if (on_floor(i) && on_floor(i + 1)) f = i;
    std::size_t nf = 1;  // lados del piso
    if (f < n) {
        while (nf < n && on_floor(f + nf + 1)) ++nf;
        while (nf < n && on_floor(f + n - 1)) f = (f + n - 1) % n, ++nf;
    }
    if (f == n || nf >= n - 1)
        throw std::invalid_argument(
            "Domain error [BlastingPy]: parameter 'outline' has no horizontal floor: its lowest side must be horizontal "
            "(rotated DXF or inclined floor?)");

    // Marco local: origen en la esquina izquierda del piso, a la y mínima (solo para los arrastres: el contorno queda
    // como lo dio el usuario); cadena de la esquina derecha a la izquierda.
    const Point o{poly[f].x, poly[f].y + (ymin - (poly[f].y - poly[0].y))};
    std::vector<Point> local, chain;
    for (const auto& q : poly) local.push_back({q.x - o.x, q.y - o.y});
    for (std::size_t k = nf; k <= n; ++k) chain.push_back(local[(f + k) % n]);
    chain.front().y = chain.back().y = 0;
    const double floor_w = chain.front().x;
    if (floor_w <= 2 * p.buffer_rd_m)
        detail::too_small(p.buffer_rd_m, "floor width " + validation::detail::num(floor_w) + " m <= 2 * buffer_rd_m");

    const auto curve =
        detail::polyline(detail::buffer_curve(chain, p.buffer_rd_m, p.lifter_rd_m, scale), 1e-12 * scale);
    if (curve.p.size() < 2 || curve.s.back() <= tol)
        detail::too_small(p.buffer_rd_m, "no curve at buffer_rd_m inside the section above lifter_rd_m");
    const double len = curve.s.back();

    struct Local {
        Zone zone;
        Point q;
        double rd, key, gap;  // key: orden en la zona; gap: mayor distancia a un vecino (contorno)
        int square = -1;
        bool fill = false;
    };
    double a2 = 0, cx = 0, cy = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& u = local[i];
        const auto& v = local[(i + 1) % n];
        const double c = u.x * v.y - v.x * u.y;
        a2 += c, cx += (u.x + v.x) * c, cy += (u.y + v.y) * c;
    }
    cx /= 3 * a2, cy /= 3 * a2;
    const auto angle = [&](Point q) {
        const double a = std::atan2(q.y - cy, q.x - cx);
        return a < 0 ? a + 2 * std::numbers::pi : a;
    };
    std::vector<Local> out;

    // Buffer: ⌈L/S⌉ + 1 repartidos por igual, con los dos extremos.
    const int nb = static_cast<int>(std::ceil(len / p.buffer_spacing_m - 1e-9)) + 1;
    std::vector<double> sb;
    for (int k = 0; k < nb; ++k) {
        sb.push_back(len * k / (nb - 1));
        const Point q = detail::at(curve, sb.back());
        out.push_back({Zone::Buffer, q, p.buffer_rd_m, angle(q), 0});
    }

    // Contorno: frente a cada punto medio, a cada extremo y en las esquinas salientes de >= 45°.
    const auto ch = detail::polyline(chain, 0);
    std::vector<std::pair<Point, double>> cont;
    for (int k = 0; k + 1 < nb; ++k) cont.push_back(detail::nearest(ch, detail::at(curve, (sb[k] + sb[k + 1]) / 2)));
    cont.push_back(detail::nearest(ch, curve.p.front()));
    cont.push_back(detail::nearest(ch, curve.p.back()));
    for (std::size_t i = 1; i + 1 < ch.p.size(); ++i) {
        const auto &a = ch.p[i - 1], &b = ch.p[i], &c = ch.p[i + 1];
        const double ux = b.x - a.x, uy = b.y - a.y, vx = c.x - b.x, vy = c.y - b.y;
        if (std::atan2(ux * vy - uy * vx, ux * vx + uy * vy) >= std::numbers::pi / 4 - 1e-9)
            cont.push_back({b, ch.s[i]});
    }
    std::sort(cont.begin(), cont.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    // Varios puntos medios sobre el arco de una esquina entrante se proyectan al mismo vértice: uno solo.
    const auto dist = [](Point a, Point b) { return std::hypot(b.x - a.x, b.y - a.y); };
    std::vector<Point> cq;
    for (const auto& c : cont)
        if (cq.empty() || dist(cq.back(), c.first) > 1e-6 * scale) cq.push_back(c.first);
    // rd y contour_over_ids: espaciamiento real, en línea recta, a los vecinos sobre la cadena (ec. 27).
    for (std::size_t i = 0; i < cq.size(); ++i) {
        const double g =
            std::max(i > 0 ? dist(cq[i - 1], cq[i]) : 0.0, i + 1 < cq.size() ? dist(cq[i], cq[i + 1]) : 0.0);
        out.push_back({Zone::Contour, cq[i], g / 2, angle(cq[i]), g});
    }

    // Arrastres: de esquina a esquina del piso.
    const int nl = static_cast<int>(std::ceil(floor_w / p.lifter_spacing_m - 1e-9)) + 1;
    for (int k = 0; k < nl; ++k) {
        const double x = floor_w * k / (nl - 1);
        out.push_back({Zone::Lifter, {x, 0}, p.lifter_rd_m, x, 0});
    }

    // Arranque: alivio en el centro; esquinas del cuadrángulo i a a_i/√2 del centro, a 45°·(i + 1) + k·90°.
    constexpr double pi = std::numbers::pi;
    std::vector<Point> last_sq;  // esquinas del último cuadrángulo, marco local
    Point cc{cx, cy};  // origen de la red: centro del arranque o, sin arranque, el centroide
    if (p.cut) {
        const auto& sq = p.cut->squares_m;
        cc = {p.cut->center.x - o.x, p.cut->center.y - o.y};
        out.push_back({Zone::Relief, cc, 0, 0, 0});
        for (std::size_t i = 0; i < sq.size(); ++i)
            for (int k = 0; k < 4; ++k) {
                const double a = std::fmod(pi / 4 * double(i + 1) + pi / 2 * k, 2 * pi), r = sq[i] / std::sqrt(2.0);
                const Point q{cc.x + r * std::cos(a), cc.y + r * std::sin(a)};
                if (!detail::inside(local, q.x, q.y))
                    validation::detail::fail("cut",
                                             "is outside the outline: the cut square " + std::to_string(i) +
                                                 " does not fit in the section (squares_m[" + std::to_string(i) +
                                                 "] in m)",
                                             sq[i]);
                out.push_back({Zone::Cut, q, std::min(r, p.stoping_rd_m), 8.0 * double(i) + a, 0, static_cast<int>(i)});
                if (i + 1 == sq.size()) last_sq.push_back(q);
            }
    }

    // Ayudas: red triangular de lado √3·Rd (filas cada 1,5·Rd, las impares corridas medio lado) desde cc.
    const double rs = p.stoping_rd_m, side = std::sqrt(3.0) * rs, row = 1.5 * rs;
    const auto chain_dist = [&](Point q) { return dist(q, detail::nearest(ch, q).first); };
    const auto in_last_square = [&](Point q) {
        if (!p.cut) return false;
        const double t = -pi / 4 * double(p.cut->squares_m.size() - 1), dx = q.x - cc.x, dy = q.y - cc.y;
        const double u = dx * std::cos(t) - dy * std::sin(t), v = dx * std::sin(t) + dy * std::cos(t);
        return std::max(std::fabs(u), std::fabs(v)) <= p.cut->squares_m.back() / 2;  // las esquinas, en el borde
    };
    const auto in_other_circle = [&](Point q) {
        return std::any_of(out.begin(), out.end(), [&](const Local& l) {
            return l.zone != Zone::Relief && l.zone != Zone::Stoping && dist(q, l.q) < l.rd;
        });
    };
    double lx0 = INFINITY, ly0 = INFINITY, lx1 = -INFINITY, ly1 = -INFINITY;
    for (const auto& q : local)
        lx0 = std::min(lx0, q.x), ly0 = std::min(ly0, q.y), lx1 = std::max(lx1, q.x), ly1 = std::max(ly1, q.y);
    std::vector<Local> grid;
    const auto keep = [&](Point q) { return chain_dist(q) >= rs - tol && !in_other_circle(q) && !in_last_square(q); };
    if (p.stoping_rows) {
        // Filas paralelas al buffer (misma curva, más adentro). La primera, donde se tocan las cuerdas de los círculos
        // del buffer (alto hb sobre su curva) y de las ayudas (rs/2 con paso √3·rs); las demás cada 1,5·rs. En cada
        // fila, paso ≤ √3·rs repartido por igual: con los dos extremos en las pares, a medio paso en las impares
        // (tresbolillo aproximado sobre la curva). Lo que no alcanzan las filas lo cierra el relleno.
        const double hb = std::sqrt(std::max(0.0, p.buffer_rd_m * p.buffer_rd_m -
                                                      p.buffer_spacing_m * p.buffer_spacing_m / 4));
        double d = p.buffer_rd_m + hb + rs / 2;
        for (int k = 0;; ++k, d += row) {
            const auto c = detail::polyline(detail::buffer_curve(chain, d, p.lifter_rd_m, scale), 1e-12 * scale);
            if (c.p.size() < 2 || c.s.back() <= tol) break;
            const double L = c.s.back();
            const int m = std::max(1, static_cast<int>(std::ceil(L / side - 1e-9)));
            for (int j = 0; j <= m - k % 2; ++j) {
                const Point q = detail::at(c, L * (j + 0.5 * (k % 2)) / m);
                if (detail::inside(local, q.x, q.y) && keep(q)) grid.push_back({Zone::Stoping, q, rs, angle(q), 0});
            }
        }
    } else
    for (auto j = static_cast<long>(std::floor((ly0 - cc.y) / row)); j <= std::ceil((ly1 - cc.y) / row); ++j) {
        const double shift = j % 2 != 0 ? side / 2 : 0.0, y = cc.y + row * double(j);
        for (auto i = static_cast<long>(std::floor((lx0 - cc.x - shift) / side));
             i <= std::ceil((lx1 - cc.x - shift) / side); ++i) {
            const Point q{cc.x + shift + side * double(i), y};
            if (detail::inside(local, q.x, q.y) && chain_dist(q) >= rs && !in_other_circle(q) && !in_last_square(q))
                grid.push_back({Zone::Stoping, q, rs, angle(q), 0});
        }
    }
    out.insert(out.end(), grid.begin(), grid.end());

    // Relleno: mientras quede algo sin cubrir, una ayuda en el punto sin cubrir más lejano de todo taladro; si está a
    // menos de Rd de la cadena, sobre la normal a la cadena que pasa por él, a Rd de ella (su círculo lo sigue cubriendo).
    std::vector<FaceHole> local_holes;
    for (const auto& l : out) local_holes.push_back({0, l.zone, -1, l.q.x, l.q.y, l.rd, true, false});
    auto open = coverage(local, local_holes, 0.02, last_sq).uncovered;
    std::vector<double> far(open.size(), INFINITY);  // distancia al taladro más cercano, se actualiza por taladro
    for (std::size_t k = 0; k < open.size(); ++k)
        for (const auto& l : out) far[k] = std::min(far[k], dist(open[k], l.q));
    for (int added = 0; !open.empty() && added < p.fill_cap;) {
        const auto target = std::max_element(far.begin(), far.end()) - far.begin();
        Point q = open[target];
        // En una cadena no convexa (hornacina), alejarse de un lado puede acercar al otro: se repite el empuje.
        for (int it = 0; it < 8; ++it) {
            const Point m = detail::nearest(ch, q).first;
            const double dq = dist(q, m);
            if (dq >= rs) break;
            const Point dir = dq > 1e-12 * scale ? Point{q.x - m.x, q.y - m.y} : Point{cx - m.x, cy - m.y};
            const double l = std::hypot(dir.x, dir.y);
            q = {m.x + rs * dir.x / l, m.y + rs * dir.y / l};
        }
        // Si ningún lugar válido cubre el punto, queda sin cubrir (lo muestra la cobertura) y no se rompe la regla.
        // Tampoco encima de otro taladro (a menos de 0,5·Rd): ese hueco queda sin cubrir y la cobertura lo dice.
        const bool ok = detail::inside(local, q.x, q.y) && chain_dist(q) >= rs - 1e-12 * scale &&
                        dist(q, open[target]) <= rs && !in_last_square(q) &&
                        std::none_of(out.begin(), out.end(), [&](const Local& l) { return dist(q, l.q) < 0.5 * rs; });
        if (ok) out.push_back({Zone::Stoping, q, rs, angle(q), 0, -1, true}), ++added;
        std::size_t w = 0;
        for (std::size_t k = 0; k < open.size(); ++k) {
            const double d = dist(open[k], q);
            if (static_cast<std::ptrdiff_t>(k) != target && (!ok || d > rs))
                open[w] = open[k], far[w++] = ok ? std::min(far[k], d) : far[k];
        }
        open.resize(w), far.resize(w);
    }
    const bool cap_hit = !open.empty();

    std::stable_sort(out.begin(), out.end(), [](const Local& a, const Local& b) {
        return a.zone != b.zone ? a.zone < b.zone : a.key < b.key;
    });
    FaceLayout lay{{}, polygon_area_m2(poly), 0, 0, {}, cap_hit, {}};
    for (std::size_t i = 0; i < out.size(); ++i) {
        const int id = static_cast<int>(i) + 1;
        lay.holes.push_back({id, out[i].zone, out[i].square, o.x + out[i].q.x, o.y + out[i].q.y, out[i].rd,
                             out[i].zone != Zone::Relief, out[i].fill});
        if (out[i].zone == Zone::Contour && !std::isnan(p.contour_spacing_m) && out[i].gap > p.contour_spacing_m)
            lay.contour_over_ids.push_back(id);
    }
    for (const auto& q : last_sq) lay.cut_square.push_back({o.x + q.x, o.y + q.y});
    auto cov = coverage(poly, lay.holes, 0.02, lay.cut_square);
    lay.coverage = cov.fraction;
    lay.uncovered_m2 = cov.uncovered_m2;
    lay.uncovered = std::move(cov.uncovered);
    return lay;
}

}  // namespace blastingpy::heading
