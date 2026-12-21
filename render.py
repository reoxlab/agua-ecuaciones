"""Render del vídeo Reox Lab «agua-ecuaciones» v1.0.0 (45,0 s, 9:16).

Dibuja la simulación SPH de modelo.py como un cuerpo de agua continuo
(campo de densidad por splatting + superficie luminosa) con las
ecuaciones apareciendo ligadas a lo que pasa: continuidad, momento,
núcleo SPH con fragmento de código, presión de Tait y veredicto medido.
Sin voz: solo ecuaciones en pantalla y música generada con ACE-Step 1.5,
normalizada a −14 LUFS. Simulado con Python/Numba.
"""

import json
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import modelo

ANCHO_PX, ALTO_PX, FPS, DURACION = 1080, 1920, 30, 45.0
CARBON = (19, 19, 21)
VINO = (128, 0, 30)
DORADO = (204, 167, 87)
BLANCO = (245, 242, 238)
GRIS = (178, 172, 164)
# Panel del tanque y vista del mundo: escala exacta de 800 px/m.
PANEL = (48, 190, 1032, 1750)
ESCALA = 800.0
MUNDO_X0, MUNDO_Y0 = -0.14, -0.10  # esquina inferior izquierda de la vista
FUENTE_MONTSERRAT = os.path.expanduser("~/.fonts/Montserrat-Variable.ttf")
FUENTE_MATE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FUENTE_MATE_SUAVE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FUENTE_CODIGO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
MUSICA = os.path.expanduser(
    "~/ace-step-1.5-test/output-agua-ecuaciones/"
    "43f33ce8-9a30-5095-7240-888ddb563e81.wav")
# Mapeo vídeo (s) -> simulación (s): cámara lenta por tramos.
MAPEO = [(0.0, 0.015), (10.0, 0.20), (16.0, 0.285), (20.0, 0.36),
         (24.0, 0.48), (30.0, 0.82), (36.0, 1.25), (42.0, 2.55)]


def fuente(tamano, peso="Bold", matematica=False, codigo=False):
    """Carga una fuente del sistema con el tamaño y peso pedidos.

    Parámetros: tamano en px; peso Montserrat; matematica usa DejaVu
    (glifos ∇ ρ ν Σ √); codigo usa DejaVu Sans Mono.
    Devuelve: un ImageFont listo para dibujar.
    """
    if codigo:
        return ImageFont.truetype(FUENTE_CODIGO, tamano)
    if matematica:
        ruta = FUENTE_MATE if peso in ("Bold", "ExtraBold") else FUENTE_MATE_SUAVE
        return ImageFont.truetype(ruta, tamano)
    f = ImageFont.truetype(FUENTE_MONTSERRAT, tamano)
    f.set_variation_by_name(peso)
    return f


def coma(valor, decimales=2):
    """Formatea un número con coma decimal, como manda la casa.

    Parámetros: valor numérico y decimales a mostrar.
    Devuelve: cadena con coma decimal (p. ej. «2,17»).
    """
    return f"{valor:.{decimales}f}".replace(".", ",")


def miles(valor):
    """Formatea un entero con punto de miles (2.628).

    Parámetros: valor entero.
    Devuelve: cadena con separador de miles español.
    """
    return f"{valor:,}".replace(",", ".")


def a_px(x, y):
    """Convierte coordenadas del mundo (m) a píxeles del fotograma.

    Parámetros: x, y en metros dentro del tanque/vista.
    Devuelve: (px, py) en el lienzo 1080×1920.
    """
    return (PANEL[0] + (x - MUNDO_X0) * ESCALA,
            PANEL[3] - (y - MUNDO_Y0) * ESCALA)


def tiempo_simulacion(t_video):
    """Mapea el segundo de vídeo al segundo de simulación (cámara lenta).

    Parámetros: t_video en [0, 42].
    Devuelve: t de simulación interpolado linealmente entre claves.
    """
    xs = [p[0] for p in MAPEO]
    ys = [p[1] for p in MAPEO]
    return float(np.interp(t_video, xs, ys))


def fondo_base():
    """Crea el fondo carbón con viñeta vino y rejilla tenue del panel.

    Parámetros: ninguno.
    Devuelve: imagen RGB 1080×1920 reutilizable en todos los fotogramas.
    """
    yy, xx = np.mgrid[0:ALTO_PX, 0:ANCHO_PX].astype(np.float32)
    dist = np.sqrt(((xx - 540) / 780.0) ** 2 + ((yy - 900) / 1250.0) ** 2)
    vineta = np.clip(1.0 - 0.55 * dist ** 2, 0.35, 1.0)
    base = np.zeros((ALTO_PX, ANCHO_PX, 3), dtype=np.float32)
    for c in range(3):
        base[:, :, c] = CARBON[c] * vineta + VINO[c] * 0.16 * (1 - vineta)
    img = Image.fromarray(base.astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    # Rejilla tenue cada 0,10 m dentro del panel.
    for gx in np.arange(0.0, modelo.ANCHO + 0.001, 0.10):
        px, _ = a_px(gx, 0)
        d.line([(px, PANEL[1]), (px, PANEL[3])], fill=(255, 255, 255, 14))
    for gy in np.arange(0.0, 1.81, 0.10):
        _, py = a_px(0, gy)
        d.line([(PANEL[0], py), (PANEL[2], py)], fill=(255, 255, 255, 14))
    return img


def cabecera(img):
    """Dibuja logo v2, «REOX LAB» y la pastilla de herramienta.

    Parámetros: img, fotograma RGB en curso.
    Devuelve: nada; dibuja sobre img. Va desde el fotograma 0.
    """
    logo = Image.open("assets/logo-v2.png").convert("RGBA")
    lado = 116
    logo = logo.resize((lado, lado), Image.LANCZOS)
    mascara = Image.new("L", (lado, lado), 0)
    ImageDraw.Draw(mascara).ellipse([0, 0, lado, lado], fill=255)
    fondo_logo = Image.new("RGBA", (lado, lado), VINO + (255,))
    img.paste(fondo_logo, (48, 34), mascara)
    img.paste(logo, (48, 34), mascara)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([48, 34, 48 + lado, 34 + lado], outline=DORADO + (255,), width=3)
    d.text((188, 58), "REOX LAB", font=fuente(56, "ExtraBold"), fill=BLANCO)
    texto = "Simulado con Python/Numba"
    f = fuente(30, "SemiBold")
    ancho = d.textlength(texto, font=f)
    x1 = ANCHO_PX - 48
    x0 = x1 - ancho - 44
    d.rounded_rectangle([x0, 62, x1, 122], radius=30,
                        fill=VINO + (235,), outline=DORADO + (255,), width=2)
    d.text(((x0 + x1) / 2, 92), texto, font=f, fill=BLANCO, anchor="mm")


def capa_agua(pos, vel):
    """Renderiza el agua como cuerpo continuo con superficie brillante.

    Parámetros: pos (N,2) en metros y vel (N,2) en m/s de las fluidas.
    Devuelve: imagen RGBA del tamaño del panel. Método: splatting de las
    partículas sobre rejilla a media resolución, desenfoque gaussiano,
    umbral suave para la superficie y degradado por velocidad (azul
    profundo → cian → espuma blanca), con borde luminoso en el contorno
    y destellos de partícula encima.
    """
    pw, ph = PANEL[2] - PANEL[0], PANEL[3] - PANEL[1]
    gw, gh = pw // 2, ph // 2
    px = ((pos[:, 0] - MUNDO_X0) * ESCALA / 2).astype(int)
    py = (gh - (pos[:, 1] - MUNDO_Y0) * ESCALA / 2).astype(int)
    dentro = (px >= 0) & (px < gw) & (py >= 0) & (py < gh)
    px, py = px[dentro], py[dentro]
    rapidez = np.linalg.norm(vel[dentro], axis=1)
    campo = np.zeros((gh, gw), dtype=np.float32)
    campo_vel = np.zeros((gh, gw), dtype=np.float32)
    np.add.at(campo, (py, px), 1.0)
    np.add.at(campo_vel, (py, px), rapidez)
    # Desenfoque gaussiano vía PIL sobre el campo normalizado a uint8.
    def desenfocar(matriz, radio):
        """Desenfoca una matriz float con gaussiano de PIL.

        Parámetros: matriz 2D y radio en px de la rejilla.
        Devuelve: matriz float desenfocada en la misma escala.
        """
        tope = max(float(matriz.max()), 1e-6)
        img8 = Image.fromarray((matriz / tope * 255).astype(np.uint8))
        img8 = img8.filter(ImageFilter.GaussianBlur(radio))
        return np.asarray(img8, dtype=np.float32) / 255.0 * tope

    campo = desenfocar(campo, 7.0)
    campo_vel = desenfocar(campo_vel, 9.0)
    velocidad_media = campo_vel / np.maximum(campo, 1e-6)
    # Superficie: alfa suave entre umbrales del campo de densidad.
    alfa = np.clip((campo - 0.013) / 0.032, 0.0, 1.0)
    alfa = alfa * alfa * (3 - 2 * alfa)
    # Degradado por velocidad: profundo → cian → espuma.
    v = np.clip(velocidad_media / 3.2, 0.0, 1.0)
    profundo = np.array([8, 84, 140], dtype=np.float32)
    cian = np.array([22, 178, 218], dtype=np.float32)
    espuma = np.array([225, 248, 255], dtype=np.float32)
    color = np.zeros((gh, gw, 3), dtype=np.float32)
    for c in range(3):
        color[:, :, c] = np.where(
            v < 0.55,
            profundo[c] + (cian[c] - profundo[c]) * (v / 0.55),
            cian[c] + (espuma[c] - cian[c]) * ((v - 0.55) / 0.45))
    # Brillo de superficie: donde el alfa crece (borde), luz cian-blanca.
    grad_y, grad_x = np.gradient(alfa)
    borde = np.clip(np.sqrt(grad_x ** 2 + grad_y ** 2) * 2.6, 0, 1)
    for c in range(3):
        color[:, :, c] += borde * (200 - color[:, :, c]) * 0.85
    rgba = np.dstack([np.clip(color, 0, 255), alfa * 242]).astype(np.uint8)
    img = Image.fromarray(rgba, "RGBA").resize((pw, ph), Image.BILINEAR)
    # Destellos: las partículas individuales como puntos de luz.
    arr = np.asarray(img).astype(np.int16)
    px2 = ((pos[:, 0] - MUNDO_X0) * ESCALA).astype(int)
    py2 = (ph - (pos[:, 1] - MUNDO_Y0) * ESCALA).astype(int)
    ok = (px2 >= 1) & (px2 < pw - 1) & (py2 >= 1) & (py2 < ph - 1)
    px2, py2 = px2[ok], py2[ok]
    for dx, dy, brillo in ((0, 0, 90), (1, 0, 40), (-1, 0, 40),
                           (0, 1, 40), (0, -1, 40)):
        arr[py2 + dy, px2 + dx, 0] += brillo // 2
        arr[py2 + dy, px2 + dx, 1] += brillo
        arr[py2 + dy, px2 + dx, 2] += brillo
        arr[py2 + dy, px2 + dx, 3] = np.maximum(
            arr[py2 + dy, px2 + dx, 3], 200)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def tanque(img):
    """Dibuja el cristal del tanque, el suelo y la escala en metros.

    Parámetros: img, fotograma en curso.
    Devuelve: nada; dibuja sobre img.
    """
    d = ImageDraw.Draw(img, "RGBA")
    x0, y_suelo = a_px(0.0, 0.0)
    x1, y_techo = a_px(modelo.ANCHO, 1.85)
    d.rounded_rectangle([PANEL[0], PANEL[1], PANEL[2], PANEL[3]], radius=26,
                        outline=(255, 255, 255, 36), width=2)
    # Paredes y suelo del tanque en dorado tenue.
    d.line([(x0, y_techo), (x0, y_suelo)], fill=DORADO + (150,), width=4)
    d.line([(x1, y_techo), (x1, y_suelo)], fill=DORADO + (150,), width=4)
    d.line([(x0 - 14, y_suelo), (x1 + 14, y_suelo)],
           fill=DORADO + (220,), width=6)
    # Escala vertical en metros a la derecha del tanque.
    f = fuente(30, "SemiBold")
    for marca in (0.0, 0.5, 1.0, 1.5):
        _, py = a_px(0, marca)
        d.line([(x0 - 26, py), (x0 - 6, py)], fill=DORADO + (200,), width=3)
        d.text((x0 - 34, py), coma(marca, 1) + " m", font=f,
               fill=GRIS, anchor="rm")


def tarjeta(ecuacion, titulo, frase, cifra=None, ancho=800):
    """Crea la tarjeta de ecuación (carbón translúcido, borde dorado).

    Parámetros: ecuacion (texto grande), titulo (rótulo), frase corta y
    cifra opcional destacada a la derecha del título.
    Devuelve: imagen RGBA de la tarjeta, lista para pegar con fundido.
    """
    alto = 252 if cifra else 232
    img = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([2, 2, ancho - 2, alto - 2], radius=28,
                        fill=(16, 16, 20, 205), outline=DORADO + (255,),
                        width=3)
    d.text((36, 30), titulo, font=fuente(34, "ExtraBold"), fill=DORADO)
    if cifra:
        d.text((ancho - 36, 30), cifra, font=fuente(38, "ExtraBold"),
               fill=BLANCO, anchor="ra")
    d.text((36, 84), ecuacion, font=fuente(62, "Bold", matematica=True),
           fill=BLANCO)
    d.text((36, alto - 58), frase, font=fuente(36, "SemiBold"), fill=GRIS)
    return img


def tarjeta_codigo():
    """Crea la tarjeta del núcleo técnico con código real de modelo.py.

    Parámetros: ninguno.
    Devuelve: imagen RGBA con la ecuación del núcleo y 5 líneas reales.
    """
    ancho, alto = 860, 430
    img = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([2, 2, ancho - 2, alto - 2], radius=28,
                        fill=(16, 16, 20, 218), outline=DORADO + (255,),
                        width=3)
    d.text((36, 28), "EL NÚCLEO SPH", font=fuente(34, "ExtraBold"),
           fill=DORADO)
    d.text((36, 80), "ρ_i = Σ_j m_j · W(r_ij, h)",
           font=fuente(54, "Bold", matematica=True), fill=BLANCO)
    lineas = [
        "suma_drho += MASA * (vrx*dwx + vry*dwy)",
        "ax -= MASA * termino * dwx",
        "ay -= MASA * termino * dwy",
        "vel[:n] += 0.5 * dt * aceleracion[:n]",
        "pos[:n] += dt * vel_xsph[:n]",
    ]
    for i, linea in enumerate(lineas):
        d.text((36, 168 + i * 50), linea, font=fuente(33, codigo=True),
               fill=(190, 230, 255))
    return img


def fundido(t, inicio, fin, entrada=0.6, salida=0.6):
    """Alfa de aparición/desaparición suave de un elemento en pantalla.

    Parámetros: t actual, inicio y fin del elemento, duraciones de
    fundido de entrada y salida en segundos.
    Devuelve: alfa en [0, 1].
    """
    if t < inicio or t > fin:
        return 0.0
    a = min(1.0, (t - inicio) / entrada) if entrada > 0 else 1.0
    b = min(1.0, (fin - t) / salida) if salida > 0 else 1.0
    return max(0.0, min(a, b))


def pegar(img, capa, xy, alfa):
    """Pega una capa RGBA con alfa global y leve desplazamiento vertical.

    Parámetros: img destino, capa, posición xy y alfa en [0, 1].
    Devuelve: nada; modifica img.
    """
    if alfa <= 0:
        return
    if alfa < 1:
        capa = capa.copy()
        canal = capa.split()[3].point(lambda v: int(v * alfa))
        capa.putalpha(canal)
    img.alpha_composite(capa, (int(xy[0]), int(xy[1] + (1 - alfa) * 26)))


def texto_centrado(img, xy, texto, f, color, alfa=1.0, ancla="mm"):
    """Dibuja texto con alfa sobre el fotograma.

    Parámetros: img, posición, texto, fuente, color, alfa y ancla PIL.
    Devuelve: nada.
    """
    if alfa <= 0:
        return
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(capa).text(xy, texto, font=f, fill=color + (255,),
                              anchor=ancla)
    if alfa < 1:
        canal = capa.split()[3].point(lambda v: int(v * alfa))
        capa.putalpha(canal)
    img.alpha_composite(capa)


def fotograma(t, datos, sim, fondo, tarjetas):
    """Compone el fotograma del segundo t del vídeo.

    Parámetros: t en [0, 45]; datos medidos; sim con snapshots; fondo
    precalculado; tarjetas de ecuación precreadas.
    Devuelve: imagen RGB 1080×1920.
    """
    if t >= 42.0:
        return tarjeta_final(min(1.0, (t - 42.0) / 0.5))
    t_sim = tiempo_simulacion(t)
    tiempos = sim["tiempos"]
    i = int(np.searchsorted(tiempos, t_sim))
    i = max(1, min(i, len(tiempos) - 1))
    frac = (t_sim - tiempos[i - 1]) / (tiempos[i] - tiempos[i - 1])
    pos = (sim["posiciones"][i - 1] * (1 - frac)
           + sim["posiciones"][i] * frac)
    vel = (sim["velocidades"][i - 1] * (1 - frac)
           + sim["velocidades"][i] * frac)
    img = fondo.copy().convert("RGBA")
    img.alpha_composite(capa_agua(pos, vel), (PANEL[0], PANEL[1]))
    tanque(img)
    cabecera(img)
    d = ImageDraw.Draw(img, "RGBA")

    # Marcador del frente mientras corre (10–17 s).
    alfa_frente = fundido(t, 10.5, 17.0)
    if alfa_frente > 0:
        frente = float(np.interp(t_sim, tiempos, sim["frente"]))
        px, py_suelo = a_px(frente, 0.0)
        _, py_alto = a_px(frente, 0.30)
        d.line([(px, py_suelo), (px, py_alto)],
               fill=DORADO + (int(255 * alfa_frente),), width=5)
        texto_centrado(img, (px, py_alto - 46),
                       coma(datos["velocidad_frente_ms"]) + " m/s",
                       fuente(46, "ExtraBold"), DORADO, alfa_frente)
    # Gancho 0–3 s.
    a = fundido(t, 0.0, 3.4, entrada=0.01, salida=0.7)
    if a > 0:
        texto_centrado(img, (540, 330), "¿Agua solo con",
                       fuente(92, "ExtraBold"), BLANCO, a)
        texto_centrado(img, (540, 438), "ecuaciones?",
                       fuente(92, "ExtraBold"), DORADO, a)
        texto_centrado(img, (540, 545), "al final, el número exacto",
                       fuente(42, "SemiBold"), GRIS, a)
    # Ecuaciones por tramo, en el aire sobre el agua, a la izquierda.
    pegar(img, tarjetas["continuidad"], (64, 236), fundido(t, 3.6, 10.2))
    pegar(img, tarjetas["momento"], (64, 236), fundido(t, 10.6, 19.8))
    pegar(img, tarjetas["codigo"], (64, 226), fundido(t, 20.2, 24.2))
    # Bucle abierto al entrar a la salpicadura.
    a = fundido(t, 24.4, 26.4, entrada=0.4, salida=0.5)
    if a > 0:
        texto_centrado(img, (470, 320), "y al chocar…",
                       fuente(64, "ExtraBold"), BLANCO, a)
        texto_centrado(img, (470, 402), "mira hasta dónde sube",
                       fuente(48, "SemiBold"), DORADO, a)
    pegar(img, tarjetas["presion"], (64, 236), fundido(t, 26.6, 35.8))
    # Marcador de altura de salpicadura junto a la pared (24–36 s).
    alfa_sal = fundido(t, 25.0, 36.0)
    if alfa_sal > 0:
        altura = float(np.interp(t_sim, tiempos, sim["altura_pared"]))
        x_pared, py = a_px(modelo.ANCHO, altura)
        d.line([(x_pared - 150, py), (x_pared, py)],
               fill=DORADO + (int(255 * alfa_sal),), width=5)
        texto_centrado(img, (x_pared - 78, py + 52),
                       coma(altura) + " m", fuente(46, "ExtraBold"),
                       DORADO, alfa_sal)

    # Veredicto 36–42 s: filas que aparecen una a una.
    a = fundido(t, 36.2, 42.0, entrada=0.6, salida=0.01)
    if a > 0:
        veredicto(img, datos, t, a)
    # «cámara lenta» discreto abajo del panel.
    texto_centrado(img, (540, 1806), "cámara lenta · sin una gota real",
                   fuente(34, "SemiBold"), GRIS, 0.9)
    return img.convert("RGB")


def veredicto(img, datos, t, alfa):
    """Dibuja la tarjeta de veredicto con las cifras medidas.

    Parámetros: img, datos medidos, t actual y alfa global.
    Devuelve: nada; las tres filas entran escalonadas desde los 36 s.
    """
    ancho, alto = 900, 470
    capa = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    d = ImageDraw.Draw(capa, "RGBA")
    d.rounded_rectangle([2, 2, ancho - 2, alto - 2], radius=30,
                        fill=(16, 16, 20, 222), outline=DORADO + (255,),
                        width=3)
    d.text((40, 34), "EL NÚMERO EXACTO", font=fuente(38, "ExtraBold"),
           fill=DORADO)
    filas = [
        ("frente medido",
         coma(datos["velocidad_frente_ms"]) + " m/s",
         "√(g·h) = " + coma(datos["velocidad_onda_sqrt_gh_ms"])
         + " m/s · error " + coma(datos["error_frente_pct"], 1) + " %"),
        ("salpicadura",
         coma(datos["altura_salpicadura_m"]) + " m",
         "desde una columna de " + coma(datos["h0_m"]) + " m"),
        ("densidad casi constante",
         "±" + coma(datos["variacion_densidad_media_pct"], 1) + " %",
         miles(datos["n_particulas"]) + " partículas, solo ecuaciones"),
    ]
    for i, (etiqueta, cifra, detalle) in enumerate(filas):
        a_fila = fundido(t, 36.6 + i * 1.5, 42.0, entrada=0.6, salida=0.01)
        if a_fila <= 0:
            continue
        y = 118 + i * 116
        d.text((40, y), etiqueta, font=fuente(36, "SemiBold"),
               fill=GRIS + (int(255 * a_fila),))
        d.text((ancho - 40, y - 8), cifra, font=fuente(58, "ExtraBold"),
               fill=BLANCO + (int(255 * a_fila),), anchor="ra")
        d.text((40, y + 52), detalle,
               font=fuente(33, "SemiBold", matematica=True),
               fill=DORADO + (int(255 * a_fila),))
    pegar(img, capa, (90, 250), alfa)


def tarjeta_final(alfa):
    """Tarjeta de suscripción de cierre (42–45 s), diseño único de la casa.

    Parámetros: alfa de entrada en [0, 1].
    Devuelve: imagen RGB vino con logo, lema y @reoxlab.
    """
    img = Image.new("RGBA", (ANCHO_PX, ALTO_PX), VINO + (255,))
    logo = Image.open("assets/logo-v2.png").convert("RGBA")
    lado = 430
    logo = logo.resize((lado, lado), Image.LANCZOS)
    mascara = Image.new("L", (lado, lado), 0)
    ImageDraw.Draw(mascara).ellipse([0, 0, lado, lado], fill=255)
    fondo_logo = Image.new("RGBA", (lado, lado), CARBON + (255,))
    img.paste(fondo_logo, ((ANCHO_PX - lado) // 2, 430), mascara)
    img.paste(logo, ((ANCHO_PX - lado) // 2, 430), mascara)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([(ANCHO_PX - lado) // 2, 430, (ANCHO_PX + lado) // 2, 430 + lado],
              outline=DORADO + (255,), width=5)
    d.text((540, 1010), "¡Suscríbete!", font=fuente(96, "ExtraBold"),
           fill=DORADO, anchor="mm")
    d.text((540, 1140), "Ciencia y tecnología sin humo",
           font=fuente(52, "SemiBold"), fill=BLANCO, anchor="mm")
    d.text((540, 1250), "@reoxlab", font=fuente(64, "ExtraBold"),
           fill=DORADO, anchor="mm")
    d.text((540, 1400), "Simulado con Python/Numba",
           font=fuente(34, "SemiBold"), fill=(235, 220, 205), anchor="mm")
    d.text((540, 1460), "Música generada con ACE-Step 1.5",
           font=fuente(34, "SemiBold"), fill=(235, 220, 205), anchor="mm")
    if alfa < 1:
        negro = Image.new("RGBA", img.size, CARBON + (255,))
        img = Image.blend(negro, img, alfa)
    return img.convert("RGB")


def preparar_simulacion():
    """Carga snapshots y resultados, y precalcula frente y altura en pared.

    Parámetros: ninguno (lee snapshots.npz y resultados.json).
    Devuelve: (datos, sim) listos para fotograma().
    """
    with open("resultados.json", encoding="utf-8") as f:
        datos = json.load(f)
    crudo = np.load("snapshots.npz")
    sim = {k: crudo[k] for k in crudo.files}
    sim["frente"] = modelo.posicion_frente(sim["posiciones"])
    junto = sim["posiciones"][:, :, 0] > modelo.ANCHO - 0.12
    alturas = np.where(junto, sim["posiciones"][:, :, 1], 0.0)
    sim["altura_pared"] = np.sort(alturas, axis=1)[:, -10]
    return datos, sim


def normalizar_musica(destino="musica-45s.wav"):
    """Normaliza la música ACE-Step a −14 LUFS y 45,0 s exactos.

    Parámetros: destino del wav normalizado.
    Devuelve: la ruta del wav listo para muxear (loudnorm en dos pasadas,
    fundido de salida en el último segundo).
    """
    medida = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", MUSICA, "-af",
         "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
         "-f", "null", "-"], capture_output=True, text=True)
    texto = medida.stderr
    bloque = texto[texto.rindex("{"):texto.rindex("}") + 1]
    m = json.loads(bloque)
    filtro = (
        f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={m['input_i']}"
        f":measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
        f":measured_thresh={m['input_thresh']}"
        f":offset={m['target_offset']}:linear=true,"
        "atrim=0:45,asetpts=PTS-STARTPTS,afade=t=out:st=44:d=1")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", MUSICA, "-af", filtro, "-ar", "48000",
                    destino], check=True)
    return destino


def renderizar(salida="agua-ecuaciones-9x16-v100.mp4"):
    """Renderiza el vídeo completo y genera portada y mosaico.

    Parámetros: ruta del mp4 de salida.
    Devuelve: dict con rutas generadas. 1.350 fotogramas por pipe a
    ffmpeg (H.264 crf 17 + AAC con la música normalizada).
    """
    datos, sim = preparar_simulacion()
    fondo = fondo_base()
    tarjetas = {
        "continuidad": tarjeta(
            "Dρ/Dt = −ρ ∇·v", "1 · CONTINUIDAD",
            "la masa no se crea: se reparte",
            cifra=miles(datos["n_particulas"]) + " partículas"),
        "momento": tarjeta(
            "Dv/Dt = −∇p/ρ + ν∇²v + g", "2 · MOMENTO",
            "presión, viscosidad y gravedad empujan"),
        "codigo": tarjeta_codigo(),
        "presion": tarjeta(
            "p = B·[(ρ/ρ0)⁷ − 1]", "3 · PRESIÓN",
            "si se comprime, empuja de vuelta", ancho=680),
    }
    musica = normalizar_musica()
    proceso = subprocess.Popen(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{ANCHO_PX}x{ALTO_PX}", "-r", str(FPS), "-i", "-",
         "-i", musica, "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "192k",
         "-t", str(DURACION), "-movflags", "+faststart", salida],
        stdin=subprocess.PIPE)
    tiempos_mosaico = [0.5, 5.0, 8.0, 12.0, 15.0, 18.0, 22.0, 25.5,
                       28.0, 30.0, 33.0, 38.0, 40.5, 43.5]
    capturas = {}
    total = int(DURACION * FPS)
    for n in range(total):
        t = n / FPS
        img = fotograma(t, datos, sim, fondo, tarjetas)
        proceso.stdin.write(img.tobytes())
        for tm in tiempos_mosaico:
            if abs(t - tm) < 0.5 / FPS:
                capturas[tm] = img.copy()
    proceso.stdin.close()
    proceso.wait()
    if proceso.returncode != 0:
        raise RuntimeError("ffmpeg falló al renderizar")
    capturas[30.0].save("agua-ecuaciones-portada.png")
    mosaico(capturas, tiempos_mosaico)
    return {"video": salida, "portada": "agua-ecuaciones-portada.png",
            "mosaico": "mosaico.png"}


def mosaico(capturas, tiempos):
    """Compone la rejilla de fotogramas etiquetados para revisión visual.

    Parámetros: capturas {t: imagen} y tiempos ordenados.
    Devuelve: nada; escribe mosaico.png (7 columnas × 2 filas).
    """
    columnas = 7
    filas = math.ceil(len(tiempos) / columnas)
    mini_w, mini_h = 270, 480
    lienzo = Image.new("RGB", (columnas * mini_w, filas * (mini_h + 34)),
                       CARBON)
    d = ImageDraw.Draw(lienzo)
    for i, tm in enumerate(tiempos):
        x = (i % columnas) * mini_w
        y = (i // columnas) * (mini_h + 34)
        lienzo.paste(capturas[tm].resize((mini_w, mini_h)), (x, y))
        d.text((x + 8, y + mini_h + 4), f"t={coma(tm, 1)} s",
               font=fuente(24, "Bold"), fill=DORADO)
    lienzo.save("mosaico.png")


if __name__ == "__main__":
    print(renderizar())
