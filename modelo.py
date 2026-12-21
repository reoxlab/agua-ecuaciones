"""Agua solo con ecuaciones: SPH 2D (WCSPH) propio en Python/Numba.

Rotura de presa en un tanque vertical: una columna de agua cae, el frente
corre por el suelo, choca con la pared derecha y salpica. Todo lo que se
ve en el vídeo sale de integrar, partícula a partícula, la continuidad
Dρ/Dt = −ρ∇·v (vía suma de núcleo) y el momento
Dv/Dt = −∇p/ρ + ν∇²v + g (vía presión de Tait y viscosidad artificial).
Sin una gota real: solo ecuaciones.

Simulado con Python/Numba. Música del vídeo generada con ACE-Step 1.5.
"""

import json
import math
import os

import numba
import numpy as np

# --- Geometría del tanque y de la columna inicial (m) ---
ANCHO = 0.95          # ancho interior del tanque
ALTO = 1.85           # alto interior del tanque
ANCHO_COLUMNA = 0.40  # ancho inicial de la columna de agua
ALTO_COLUMNA = 0.80   # altura inicial h0 de la columna
DX = 0.011            # separación inicial entre partículas
H_SUAVIZADO = 1.3 * DX  # longitud de suavizado h del núcleo SPH
RHO0 = 1000.0         # densidad de referencia del agua (kg/m³)
GRAVEDAD = 9.81       # g (m/s²)
C_SONIDO = 20.0       # velocidad del sonido artificial c0 (m/s)
ALFA_VISCOSIDAD = 0.15  # viscosidad artificial de Monaghan (adimensional)
EPS_XSPH = 0.5
DELTA_SPH = 0.15
W_EN_DX = None  # W(dx, h), se fija tras definir el núcleo (abajo)       # difusión de densidad δ-SPH (Antuono)        # corrección XSPH de la velocidad de advección
DT = 0.00009           # paso temporal (s), cumple CFL con c0
T_TOTAL = 2.6         # tiempo simulado total (s)
CADA_SNAPSHOT = 50    # guardar estado cada 50 pasos (0,005 s)
MASA = RHO0 * DX * DX  # masa por partícula (kg, por metro de espesor)
B_TAIT = RHO0 * C_SONIDO ** 2 / 7.0  # constante B de la ecuación de Tait
SIGMA_NUCLEO = 7.0 / (4.0 * math.pi * H_SUAVIZADO ** 2)  # Wendland C2 en 2D
_Q_DX = DX / H_SUAVIZADO
W_EN_DX = SIGMA_NUCLEO * (1.0 - 0.5 * _Q_DX) ** 4 * (2.0 * _Q_DX + 1.0)


def crear_particulas():
    """Crea las partículas fluidas y de frontera del tanque.

    Parámetros: ninguno (usa las constantes del módulo).
    Devuelve: (pos, es_fluida) con pos de forma (N, 2) en metros; las
    fluidas van primero y las de frontera (fijas, 3 capas fuera del
    tanque) después. La columna inicial ocupa x < ANCHO_COLUMNA,
    y < ALTO_COLUMNA sobre una rejilla regular de paso DX.
    """
    fluidas = []
    nx = int(round(ANCHO_COLUMNA / DX))
    ny = int(round(ALTO_COLUMNA / DX))
    for i in range(nx):
        for j in range(ny):
            fluidas.append(((i + 0.5) * DX, (j + 0.5) * DX))
    frontera = []
    capas = 3
    # Suelo: 3 capas bajo y=0, extendidas más allá de las paredes.
    for capa in range(capas):
        y = -(capa + 0.5) * DX
        x = -capas * DX + 0.5 * DX
        while x < ANCHO + capas * DX:
            frontera.append((x, y))
            x += DX
    # Paredes izquierda y derecha: 3 capas fuera, hasta el alto total.
    for capa in range(capas):
        for x in (-(capa + 0.5) * DX, ANCHO + (capa + 0.5) * DX):
            y = 0.5 * DX
            while y < ALTO:
                frontera.append((x, y))
                y += DX
    pos = np.array(fluidas + frontera, dtype=np.float64)
    es_fluida = np.zeros(len(pos), dtype=np.bool_)
    es_fluida[:len(fluidas)] = True
    return pos, es_fluida


@numba.njit(cache=False, fastmath=True)
def nucleo_y_gradiente(rx, ry):
    """Evalúa el núcleo Wendland C2 y su gradiente respecto a i.

    Parámetros: rx, ry = r_i − r_j en metros.
    Devuelve: (W, dW/dx, dW/dy); W en 1/m². Soporte compacto 2h: fuera
    de ese radio devuelve ceros. Es la W(r, h) que aparece en pantalla.
    """
    r2 = rx * rx + ry * ry
    soporte = 2.0 * H_SUAVIZADO
    if r2 >= soporte * soporte or r2 == 0.0:
        if r2 == 0.0:
            return SIGMA_NUCLEO, 0.0, 0.0
        return 0.0, 0.0, 0.0
    r = math.sqrt(r2)
    q = r / H_SUAVIZADO
    # Wendland C2: f(q) = (1 - q/2)^4 (2q + 1), estable sin emparejamiento.
    f = (1.0 - 0.5 * q) ** 4 * (2.0 * q + 1.0)
    df = -5.0 * q * (1.0 - 0.5 * q) ** 3
    w = SIGMA_NUCLEO * f
    dwdr = SIGMA_NUCLEO * df / H_SUAVIZADO
    return w, dwdr * rx / r, dwdr * ry / r


@numba.njit(cache=False, fastmath=True)
def construir_rejilla(pos, origen_x, origen_y, celda, nx, ny, inicios, orden):
    """Ordena las partículas por celda (counting sort) para buscar vecinas.

    Parámetros: pos (N,2); origen y tamaño de celda en metros; nx, ny
    celdas por eje; inicios y orden son arreglos de trabajo reutilizables.
    Devuelve: nada; inicios[c]..inicios[c+1] delimita en orden los
    índices de la celda c. Celda = h, así que el soporte 2h toca 5×5
    celdas vecinas.
    """
    n = pos.shape[0]
    for c in range(nx * ny + 1):
        inicios[c] = 0
    for i in range(n):
        cx = int((pos[i, 0] - origen_x) / celda)
        cy = int((pos[i, 1] - origen_y) / celda)
        if cx < 0:
            cx = 0
        elif cx >= nx:
            cx = nx - 1
        if cy < 0:
            cy = 0
        elif cy >= ny:
            cy = ny - 1
        inicios[cy * nx + cx + 1] += 1
    for c in range(nx * ny):
        inicios[c + 1] += inicios[c]
    # Segunda pasada: colocar cada partícula en su hueco (copia de inicios
    # en la cola del arreglo orden no es posible; se usa un cursor local
    # apoyado en inicios desplazado, restaurado al final).
    for i in range(n):
        cx = int((pos[i, 0] - origen_x) / celda)
        cy = int((pos[i, 1] - origen_y) / celda)
        if cx < 0:
            cx = 0
        elif cx >= nx:
            cx = nx - 1
        if cy < 0:
            cy = 0
        elif cy >= ny:
            cy = ny - 1
        c = cy * nx + cx
        orden[inicios[c]] = i
        inicios[c] += 1
    # Restaurar inicios a su significado (inicio de cada celda).
    for c in range(nx * ny, 0, -1):
        inicios[c] = inicios[c - 1]
    inicios[0] = 0


@numba.njit(cache=False, fastmath=True, parallel=True)
def calcular_densidades(pos, inicios, orden, origen_x, origen_y, celda,
                        nx, ny, densidad):
    """Calcula ρ_i = Σ_j m_j·W(r_ij, h) para todas las partículas.

    Parámetros: pos (N,2), rejilla ya construida y densidad de salida.
    Devuelve: nada; rellena densidad en kg/m³. Incluye el término propio
    y a las partículas de frontera, que así «sienten» el agua.
    """
    n = pos.shape[0]
    for i in numba.prange(n):
        cx = int((pos[i, 0] - origen_x) / celda)
        cy = int((pos[i, 1] - origen_y) / celda)
        suma = 0.0
        for gy in range(cy - 2, cy + 3):
            if gy < 0 or gy >= ny:
                continue
            for gx in range(cx - 2, cx + 3):
                if gx < 0 or gx >= nx:
                    continue
                c = gy * nx + gx
                for k in range(inicios[c], inicios[c + 1]):
                    j = orden[k]
                    w, _, _ = nucleo_y_gradiente(pos[i, 0] - pos[j, 0],
                                                 pos[i, 1] - pos[j, 1])
                    suma += MASA * w
        densidad[i] = suma


@numba.njit(cache=False, fastmath=True, parallel=True)
def calcular_aceleraciones(pos, vel, densidad, presion, es_fluida,
                           inicios, orden, origen_x, origen_y, celda,
                           nx, ny, aceleracion, vel_xsph, drho):
    """Calcula Dv/Dt = −∇p/ρ + viscosidad + g en forma SPH simétrica.

    Parámetros: estado completo, rejilla construida y arreglos de salida
    aceleracion y vel_xsph (velocidad de advección corregida).
    Devuelve: nada. La presión viene de Tait; la viscosidad artificial de
    Monaghan solo actúa cuando dos partículas se acercan. Las partículas
    de frontera no aceleran (velocidad cero impuesta).
    """
    n = pos.shape[0]
    for i in numba.prange(n):
        if not es_fluida[i]:
            aceleracion[i, 0] = 0.0
            aceleracion[i, 1] = 0.0
            vel_xsph[i, 0] = 0.0
            vel_xsph[i, 1] = 0.0
            drho[i] = 0.0
            continue
        cx = int((pos[i, 0] - origen_x) / celda)
        cy = int((pos[i, 1] - origen_y) / celda)
        ax = 0.0
        ay = -GRAVEDAD
        xsx = 0.0
        xsy = 0.0
        suma_drho = 0.0
        pi_sobre_rho2 = presion[i] / (densidad[i] * densidad[i])
        for gy in range(cy - 2, cy + 3):
            if gy < 0 or gy >= ny:
                continue
            for gx in range(cx - 2, cx + 3):
                if gx < 0 or gx >= nx:
                    continue
                c = gy * nx + gx
                for k in range(inicios[c], inicios[c + 1]):
                    j = orden[k]
                    if j == i:
                        continue
                    rx = pos[i, 0] - pos[j, 0]
                    ry = pos[i, 1] - pos[j, 1]
                    w, dwx, dwy = nucleo_y_gradiente(rx, ry)
                    if w == 0.0:
                        continue
                    vrx = vel[i, 0] - vel[j, 0]
                    vry = vel[i, 1] - vel[j, 1]
                    vr = vrx * rx + vry * ry
                    pi_visc = 0.0
                    if vr < 0.0:
                        mu = (H_SUAVIZADO * vr
                              / (rx * rx + ry * ry + 0.01 * H_SUAVIZADO ** 2))
                        rho_media = 0.5 * (densidad[i] + densidad[j])
                        pi_visc = -ALFA_VISCOSIDAD * C_SONIDO * mu / rho_media
                    # Presión artificial de Monaghan: repele partículas
                    # que se acercan a menos de dx (anti-emparejamiento).
                    presion_artificial = (
                        0.10 * (pi_sobre_rho2
                                + presion[j] / (densidad[j] * densidad[j]))
                        * (w / W_EN_DX) ** 4)
                    termino = (pi_sobre_rho2
                               + presion[j] / (densidad[j] * densidad[j])
                               + pi_visc + presion_artificial)
                    ax -= MASA * termino * dwx
                    ay -= MASA * termino * dwy
                    peso_xsph = EPS_XSPH * MASA / densidad[j] * w
                    xsx += peso_xsph * (vel[j, 0] - vel[i, 0])
                    xsy += peso_xsph * (vel[j, 1] - vel[i, 1])
                    # Continuidad: Dρ/Dt = Σ m_j (v_i - v_j)·∇W_ij,
                    # más difusión δ-SPH que suaviza el campo de densidad.
                    suma_drho += MASA * (vrx * dwx + vry * dwy)
                    psi = (2.0 * (densidad[i] - densidad[j])
                           / (rx * rx + ry * ry + 0.01 * H_SUAVIZADO ** 2))
                    suma_drho += (DELTA_SPH * H_SUAVIZADO * C_SONIDO
                                  * MASA / densidad[j] * psi
                                  * (rx * dwx + ry * dwy))
        aceleracion[i, 0] = ax
        aceleracion[i, 1] = ay
        vel_xsph[i, 0] = vel[i, 0] + xsx
        vel_xsph[i, 1] = vel[i, 1] + xsy
        drho[i] = suma_drho


def presion_tait(densidad):
    """Ecuación de estado de Tait: p = B[(ρ/ρ0)^7 − 1].

    Parámetros: densidad en kg/m³ (arreglo).
    Devuelve: presión en Pa; se recorta a cero para evitar atracción espuria
    en la superficie libre cuando ρ < ρ0.
    """
    p = B_TAIT * ((densidad / RHO0) ** 7 - 1.0)
    return np.maximum(p, 0.0)


def simular(t_total=T_TOTAL, guardar_snapshots=True):
    """Integra la rotura de presa con leapfrog (kick-drift-kick).

    Parámetros: t_total en segundos de simulación; guardar_snapshots
    decide si se conserva la trayectoria para el render.
    Devuelve: dict con snapshots (posiciones, velocidades y densidades de
    las fluidas cada 0,005 s), tiempos y el estado final. Determinista:
    sin aleatoriedad en ninguna parte.
    """
    pos, es_fluida = crear_particulas()
    n = len(pos)
    n_fluidas = int(es_fluida.sum())
    vel = np.zeros((n, 2), dtype=np.float64)
    densidad = np.full(n, RHO0)
    densidad_suma = np.full(n, RHO0)
    drho = np.zeros(n)
    aceleracion = np.zeros((n, 2))
    vel_xsph = np.zeros((n, 2))
    celda = H_SUAVIZADO
    origen_x, origen_y = -4 * DX, -4 * DX
    nx = int((ANCHO + 8 * DX) / celda) + 2
    ny = int((ALTO + 8 * DX) / celda) + 2
    inicios = np.zeros(nx * ny + 1, dtype=np.int64)
    orden = np.zeros(n, dtype=np.int64)
    snaps_pos, snaps_vel, snaps_rho, tiempos = [], [], [], []

    def derivadas():
        """Recalcula densidad de frontera, presión y aceleración actuales.

        Parámetros: ninguno (cierra sobre el estado de simular).
        Devuelve: nada; actualiza densidad (frontera), aceleracion,
        vel_xsph y drho. La densidad fluida se integra con la continuidad.
        """
        construir_rejilla(pos, origen_x, origen_y, celda, nx, ny,
                          inicios, orden)
        # La frontera toma su densidad de la suma de núcleo (siente el
        # agua); la fluida integra la continuidad con δ-SPH.
        calcular_densidades(pos, inicios, orden, origen_x, origen_y,
                            celda, nx, ny, densidad_suma)
        densidad[~es_fluida] = densidad_suma[~es_fluida]
        presion = presion_tait(densidad)
        calcular_aceleraciones(pos, vel, densidad, presion, es_fluida,
                               inicios, orden, origen_x, origen_y, celda,
                               nx, ny, aceleracion, vel_xsph, drho)

    derivadas()
    densidad[:n_fluidas] = densidad_suma[:n_fluidas]
    derivadas()
    t = 0.0
    proximo_snapshot = 0.0
    while True:
        if guardar_snapshots and t >= proximo_snapshot - 1e-12:
            snaps_pos.append(pos[:n_fluidas].astype(np.float32).copy())
            snaps_vel.append(vel[:n_fluidas].astype(np.float32).copy())
            snaps_rho.append(densidad[:n_fluidas].astype(np.float32).copy())
            tiempos.append(proximo_snapshot)
            proximo_snapshot += CADA_SNAPSHOT * DT
        if t >= t_total - 1e-12:
            break
        # dt adaptativo: CFL acústico y condición de fuerza, con techo DT.
        # Evita que una partícula apretada contra la pared salga disparada.
        amax = float(np.linalg.norm(aceleracion[:n_fluidas], axis=1).max())
        vmax = float(np.linalg.norm(vel[:n_fluidas], axis=1).max())
        dt = min(DT,
                 0.25 * H_SUAVIZADO / (C_SONIDO + vmax),
                 0.25 * math.sqrt(H_SUAVIZADO / max(amax, 1.0)),
                 t_total - t)
        # Kick-drift-kick: media patada, deriva con XSPH, media patada.
        vel[:n_fluidas] += 0.5 * dt * aceleracion[:n_fluidas]
        densidad[:n_fluidas] += 0.5 * dt * drho[:n_fluidas]
        derivadas_vel = vel_xsph.copy()
        derivadas_vel[:n_fluidas] += 0.5 * dt * aceleracion[:n_fluidas]
        pos[:n_fluidas] += dt * derivadas_vel[:n_fluidas]
        derivadas()
        vel[:n_fluidas] += 0.5 * dt * aceleracion[:n_fluidas]
        densidad[:n_fluidas] += 0.5 * dt * drho[:n_fluidas]
        t += dt
    return {
        "tiempos": np.array(tiempos),
        "posiciones": np.array(snaps_pos),
        "velocidades": np.array(snaps_vel),
        "densidades": np.array(snaps_rho),
        "n_fluidas": n_fluidas,
        "pos_final": pos,
        "es_fluida": es_fluida,
    }


def posicion_frente(posiciones):
    """Posición del frente de agua en cada snapshot, en metros.

    Parámetros: posiciones (S, N, 2) de las partículas fluidas.
    Devuelve: arreglo (S,) con el percentil 99,5 de x entre partículas
    con y < 0,08 m (la lengua que corre por el suelo), suavizado con
    media móvil de 5 snapshots para que una gota suelta no mande.
    """
    frente = np.empty(len(posiciones))
    for s in range(len(posiciones)):
        bajas = posiciones[s][posiciones[s][:, 1] < 0.08]
        frente[s] = np.percentile(bajas[:, 0], 99.5) if len(bajas) else 0.0
    nucleo = np.ones(5) / 5.0
    return np.convolve(np.pad(frente, 2, mode="edge"), nucleo, mode="valid")


def medir(sim):
    """Mide las cifras del vídeo a partir de la trayectoria simulada.

    Parámetros: sim, el dict de simular().
    Devuelve: dict serializable con N, velocidad del frente ajustada
    (ventana x de 0,45 a 0,75 m), referencias √(g·h0) y 2√(g·h0) de
    Ritter, error %, instante de impacto, altura de salpicadura junto a
    la pared derecha y variación de densidad. Nada escrito a mano.
    """
    tiempos = sim["tiempos"]
    posiciones = sim["posiciones"]
    frente = posicion_frente(posiciones)
    ventana = (frente >= 0.45) & (frente <= 0.75)
    pendiente, ordenada = np.polyfit(tiempos[ventana], frente[ventana], 1)
    v_ritter = 2.0 * math.sqrt(GRAVEDAD * ALTO_COLUMNA)
    v_onda = math.sqrt(GRAVEDAD * ALTO_COLUMNA)
    impacto = tiempos[np.argmax(frente >= ANCHO - 0.03)]
    # Salpicadura: y máxima junto a la pared derecha tras el impacto.
    tras = tiempos >= impacto
    junto_pared = posiciones[:, :, 0] > ANCHO - 0.12
    alturas = np.where(junto_pared, posiciones[:, :, 1], 0.0)
    # Robusta: la décima partícula más alta junto a la pared en cada
    # instante; una gota suelta no define la salpicadura.
    decima = np.sort(alturas, axis=1)[:, -10]
    altura_max = float(decima[tras].max())
    t_altura = float(tiempos[tras][np.argmax(decima[tras])])
    densidades = sim["densidades"]
    variacion = np.abs(densidades / RHO0 - 1.0)
    return {
        "n_particulas": int(sim["n_fluidas"]),
        "dx_m": DX,
        "h0_m": ALTO_COLUMNA,
        "velocidad_frente_ms": float(pendiente),
        "velocidad_onda_sqrt_gh_ms": float(v_onda),
        "velocidad_ritter_2sqrt_gh_ms": float(v_ritter),
        "error_frente_pct": float(abs(pendiente - v_onda) / v_onda * 100),
        "error_frente_ritter_pct": float(abs(pendiente - v_ritter) / v_ritter * 100),
        "ventana_ajuste_m": [0.45, 0.75],
        "instante_impacto_s": float(impacto),
        "altura_salpicadura_m": altura_max,
        "instante_salpicadura_s": t_altura,
        "salpicadura_sobre_h0_m": float(altura_max - ALTO_COLUMNA),
        "variacion_densidad_media_pct": float(variacion.mean() * 100),
        "variacion_densidad_p90_pct": float(np.percentile(variacion, 90) * 100),
        "frente_final_m": float(frente[-1]),
        "t_total_s": float(tiempos[-1]),
    }


def resultados(directorio="."):
    """Corre la simulación completa, mide y guarda resultados y snapshots.

    Parámetros: directorio donde escribir resultados.json y
    snapshots.npz (este último no va al repo).
    Devuelve: el dict de mediciones de medir().
    """
    sim = simular()
    datos = medir(sim)
    with open(os.path.join(directorio, "resultados.json"), "w",
              encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    np.savez_compressed(
        os.path.join(directorio, "snapshots.npz"),
        tiempos=sim["tiempos"], posiciones=sim["posiciones"],
        velocidades=sim["velocidades"], densidades=sim["densidades"])
    return datos


if __name__ == "__main__":
    print(json.dumps(resultados(), indent=2, ensure_ascii=False))
