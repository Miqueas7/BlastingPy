# Ejemplo 8 - Validación contra valores publicados

[English](README.md) | [Español](README.es.md)

## Qué hace

Compara 92 resultados de BlastingPy con números impresos en fuentes publicadas
(tablas, ejemplos resueltos y rótulos de figuras) e imprime el error de cada
uno. Ningún valor de referencia se calculó con BlastingPy. Las tolerancias son
absolutas, en la unidad del caso.

| Casos | Referencia | Tolerancia |
|---|---|---|
| Ajuste de la ley de sitio con los 184 eventos de BIVDEP (K, K 2-sigma, β, R²), en unidades imperiales y SI | OSMRE BIVDEP (2019), pp. 14 y 19-22 del PDF | media unidad de la última cifra impresa |
| Carga por retardo a partir de la distancia escalada, distancia escalada cúbica | USBM Bulletin 656, pp. 71-72 | media unidad |
| Límites de vibración a frecuencias y distancias dadas | RI 8507, Tabla 13 y Fig. B-1; BS 7385-2 (Malam, p. 145); DIN 4150-3 (Miller, p. 282); 30 CFR 816.67(d)(2) | media unidad |
| Suma vectorial pico, 5 filas | manual de Instantel Blastware, Fig. 24, p. 4-9 | 0,001 (las entradas están impresas redondeadas) |
| Coeficientes de sobrepresión aérea, niveles predichos, psi a dB y límites | RI 8485 (Tabla B-1, pp. 4, 60, 66); OSMRE BLEP v2.0, p. 39 del PDF | media unidad |
| Final de la recta C-slow de banco en carbón (SD 350 ft/lb^(1/3)) | RI 8485, Fig. B-1, p. 78 | 5 % (leído de la figura) |
| Alcances de proyección de rocas, velocidad de salida, taco mínimo y carga lineal | Richards & Moore (en Moore 2005), pp. 25-30; Moore & Richards (2005), pp. 5-17 | media unidad |
| Distancia media y PPV de Holmberg-Persson | Iverson et al. (2008), NIOSH, p. 9 del PDF | media unidad («≈1650»: 5 mm/s) |
| Término logarítmico de Holmberg-Persson y PPV crítico | Onederra & Esen (2004), Tablas 1, 7 y 11 | 0,0005-0,001 y 1 mm/s (la fuente redondea sus entradas) |
| Burden, taco, sobreperforación y espaciamiento de Konya; Ash para taladros de 7,25 in | Konya & Walter, FHWA (1991), pp. 111-119, 159-162, 407; USBM IC 8550, Tabla 4 | media unidad |
| Presión de explosión, radios de daño, presión en la pared con carga desacoplada, espaciamiento de contorno | Hustrulid & Johnson (2008), NIOSH; Hustrulid (2007), pp. 22-24 del PDF | media unidad (presión de explosión: 5 MPa) |

## Notas sobre las fuentes

- **Hustrulid & Johnson (2008), pp. 9-10.** El ejemplo resuelto imprime αh 0,17,
  αe 0,56 y Pw 272 MPa. Son erratas: sus ecs. 12-13 multiplican por υ, mientras
  que la ec. 11 (y Hustrulid 2007) dividen entre υ. Bien calculados dan 0,976,
  0,746 y 248 MPa. BlastingPy sigue la ec. 11, así que 272 MPa no se usa como
  referencia; la presión en la pared se comprueba contra Hustrulid (2007).
- **Instantel, Fig. 24.** La fila 5 imprime 0,440; con sus propias componentes
  sale 0.438. Se deja fuera.
- **RI 8485, Fig. B-1.** El rango de cada ecuación se lee de la recta dibujada;
  la de banco en carbón C-slow termina cerca de SD 350 ft/lb^(1/3).

## Ejecútalo

```bash
pip install "blastingpy>=0.3.1"
python run.py          # imprime la tabla y la comprueba
python run.py out/     # además guarda out/validation.csv
```

Termina en `assert`: si corre sin errores, los 92 casos están dentro de su
tolerancia. `data/bivdep_example.csv` son los datos públicos de OSMRE (BIVDEP).
