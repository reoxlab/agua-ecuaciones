# SPEC — agua-ecuaciones (Reox Lab v1.0.0)

- **Publicación prevista:** domingo 24 de enero de 2027, 19:00 CST.
  Textos en borrador, sin aprobar; publicación solo con visto bueno de
  Francisco por vídeo.
- **Formato:** 45,0 s exactos, 1080×1920, 30 fps, H.264 yuv420p +
  AAC 192k. Sin voz: ecuaciones en pantalla y música.
- **Música:** soundtrack instrumental generado con ACE-Step 1.5 (MIT)
  en Magi, 45 s, normalizado a −14 LUFS (loudnorm en dos pasadas).
  Crédito en tarjeta final y textos: «Música generada con ACE-Step 1.5».
- **Marca:** carbón #131315, vino #80001E, dorado #CCA757; Montserrat
  (DejaVu Sans solo para glifos matemáticos y código); logo v2 circuito
  dorado en cabecera desde el fotograma 0; pastilla «Simulado con
  Python/Numba»; tarjeta de suscripción solo al final («Ciencia y
  tecnología sin humo» + @reoxlab). Español, coma decimal, SI.
  Sin leyenda de crédito a la fuente en vídeo ni textos.

## Concepto y guion

Agua simulada de verdad con ecuaciones propias: SPH 2D (WCSPH,
Python/Numba), rotura de presa en tanque vertical que llena el 9:16.
Columna de 0,40 m × 0,80 m, tanque de 0,95 m, 2.628 partículas,
2,6 s de simulación en cámara lenta con mapeo por tramos.

1. **0–3 s Gancho:** la columna ya cayendo, «¿Agua solo con
   ecuaciones?» + «al final, el número exacto». Sin código.
2. **3–10 s Continuidad:** Dρ/Dt = −ρ∇·v, «la masa no se crea: se
   reparte», cifra 2.628 partículas.
3. **10–20 s Momento:** Dv/Dt = −∇p/ρ + ν∇²v + g; marcador del frente
   con su velocidad medida; impacto con la pared hacia los 16 s.
4. **20–24 s Núcleo técnico:** ρ_i = Σ_j m_j·W(r_ij, h) + fragmento
   real de 5 líneas de modelo.py.
5. **24–36 s Bucle y presión:** «y al chocar… mira hasta dónde sube»;
   p = B·[(ρ/ρ0)⁷ − 1]; marcador de altura de salpicadura en metros.
6. **36–42 s Veredicto:** frente 2,15 m/s frente a √(g·h) = 2,80 m/s
   (error 23,4 %), salpicadura 1,68 m, densidad ±2,2 %.
7. **42–45 s Tarjeta final** vino con logo, lema y @reoxlab.

## Física y mediciones (modelo.py)

WCSPH con núcleo Wendland C2 (h = 1,3·dx, dx = 0,011 m), continuidad
integrada con δ-SPH (δ = 0,15), viscosidad artificial de Monaghan
(α = 0,15), XSPH (ε = 0,5), presión artificial anti-emparejamiento,
ecuación de Tait (ρ0 = 1.000 kg/m³, c0 = 20 m/s), frontera dinámica y
dt adaptativo. Vecinas por rejilla hash, bucles Numba en paralelo.

Medido en la corrida del vídeo (resultados.json): frente 2,15 m/s
(ajuste x = 0,45–0,75 m) frente a √(g·h0) = 2,80 m/s, error 23,4 %;
impacto a los 0,28 s; salpicadura robusta 1,68 m; variación media de
densidad ±2,2 %. El agua se dibuja como cuerpo continuo (splatting de
densidad + superficie luminosa) coloreado por velocidad, con destellos
de partícula encima.

## Entregables

Repo en Magi `~/agua-ecuaciones` (rama dev; Gitea privado
fpena/agua-ecuaciones y GitHub público reoxlab/agua-ecuaciones, dev por
defecto): modelo.py, render.py, tests, README, SPEC, resultados.json,
mp4, portada t = 30 s y mosaico. Copias en la VM:
`~/workspace/reoxlab/agua-ecuaciones-9x16-v100.mp4`, portada y textos
borrador para 6 redes (X ≤ 280 caracteres, #cfd).
