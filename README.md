# Agua solo con ecuaciones — Reox Lab

Vídeo vertical de 45,0 s (1080×1920, 30 fps), sin voz: solo ecuaciones
en pantalla y música. Una columna de agua cae en un tanque, el frente
corre por el suelo, choca con la pared y el chorro sube hasta más del
doble de la altura inicial. Sin una gota real: solo ecuaciones.

**Simulado con Python/Numba.** Música generada con ACE-Step 1.5 (MIT),
instrumental, normalizada a −14 LUFS.

## El modelo

SPH 2D propio (hidrodinámica de partículas suavizadas, WCSPH) en
`modelo.py`, acelerado con Numba y búsqueda de vecinas por rejilla:

- Continuidad integrada por partícula: Dρ/Dt = Σ m_j (v_i − v_j)·∇W_ij,
  con difusión δ-SPH de Antuono (δ = 0,15).
- Momento en forma simétrica: Dv/Dt = −∇p/ρ + viscosidad artificial de
  Monaghan (α = 0,15) + g, con corrección XSPH (ε = 0,5) y presión
  artificial anti-emparejamiento.
- Presión de Tait: p = B·[(ρ/ρ0)⁷ − 1], ρ0 = 1.000 kg/m³,
  c0 = 20 m/s.
- Núcleo Wendland C2, h = 1,3·dx, dx = 0,011 m; partículas de frontera
  dinámicas (3 capas) en suelo y paredes; dt adaptativo (CFL + fuerza).
- Tanque de 0,95 m de ancho; columna inicial de 0,40 m × 0,80 m;
  2,6 s de simulación en cámara lenta.

Las ecuaciones aparecen en pantalla ligadas a lo que pasa: continuidad
al caer, momento mientras el frente corre, núcleo SPH con fragmento de
código real y presión de Tait durante la salpicadura.

## Cifras medidas (resultados.json)

- Partículas fluidas: **2.628**.
- Velocidad del frente (ajuste lineal entre x = 0,45 m y x = 0,75 m):
  **2,15 m/s**, frente a √(g·h0) = **2,80 m/s** con h0 = 0,80 m:
  error **23,4 %** (el frente real va más lento que la onda ideal por
  la viscosidad, la fricción con el suelo y porque la columna es
  finita y se va agotando).
- Impacto con la pared derecha a los **0,28 s** de simulación.
- Altura de salpicadura junto a la pared (décima partícula más alta,
  medida robusta): **1,68 m**, desde una columna de 0,80 m.
- Variación media de densidad: **±2,2 %** (agua casi incompresible).

## Cómo correr

```bash
python3 modelo.py    # simula, mide y escribe resultados.json + snapshots.npz
python3 render.py    # renderiza el mp4, la portada (t=30 s) y mosaico.png
python3 -m pytest tests/ -q
```

Requiere Python con NumPy, Numba y Pillow, y ffmpeg. La música se lee
de la instalación local de ACE-Step 1.5 en Magi (ruta en `render.py`).

## Archivos

- `modelo.py` — simulación SPH y mediciones.
- `render.py` — composición del vídeo (agua como cuerpo continuo por
  splatting de densidad, tarjetas de ecuaciones, tarjeta final).
- `tests/test_modelo.py` — pruebas del núcleo, el frente y la salpicadura.
- `resultados.json` — cifras medidas de la corrida del vídeo.
- `agua-ecuaciones-9x16-v100.mp4` — máster v1.0.0.
- `agua-ecuaciones-portada.png` — fotograma de t = 30 s.
- `SPEC.md` — especificación breve del diseño.

Ciencia y tecnología sin humo — @reoxlab
