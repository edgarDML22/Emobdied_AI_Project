# Tarea T04: Detección de emociones vía Webcam integrando Ollama (Moondream/Llava)
# Edgar Daniel Martínez López - Octubre 2026
#
# Diagnóstico (nov 2026, CPU i5-1135G7 sin GPU, 30 fotos etiquetadas):
#   - Moondream tardaba ~21 s por captura y acertaba 12/30 (40%). El 78% del tiempo es
#     evaluar los 729 tokens de la imagen: moondream SIEMPRE re-escala a 378x378, así que
#     reducir el recorte a 224 px no ahorraba nada. Ningún prompt baja ese piso de ~16 s.
#   - Otros VLM en Ollama son peores en CPU: qwen2.5vl:3b ~75 s y qwen3-vl:2b ~45 s
#     (~1000 tokens por imagen sin importar su tamaño).
#   - Nombrar las emociones en el prompt hace que moondream responda "happy" casi siempre.
# Solución:
#   - La emoción en tiempo real la da un clasificador facial dedicado (HSEmotion,
#     EfficientNet-B0 entrenado en AffectNet): ~30 ms por rostro y 65/90 (72%) de aciertos
#     en tres datasets (AffectNet, CK+, RAF-DB) contra 40% de moondream.
#   - Ollama se mantiene para la descripción visual (tecla 'E' / modo auto), ahora con el
#     modelo precargado y keep_alive para no pagar la carga en cada captura.
#   - Los recortes se toman del fotograma LIMPIO (antes se enviaban con la caja y el texto
#     "Face: 0.95" dibujados encima).

import os
import cv2
import numpy as np
import threading
import time
import base64
import psutil
import requests

from t01_deteccion_rostros import inicializar_detector_yunet, descargar_modelo_si_no_existe

# ------------------------------------------------------------------------------------------
# Configuración Global
# ------------------------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
MODELOS_OLLAMA = ["moondream", "llava"]  # 'moondream' (1.8B, ~17 s en CPU) o 'llava' (7B, ~60 s)
MODELO_OLLAMA = MODELOS_OLLAMA[0]
KEEP_ALIVE = "30m"           # Mantener el VLM cargado en RAM entre capturas
INTERVALO_ANALISIS = 3.0     # Segundos entre análisis VLM automáticos (modo auto)

# Clasificador facial de emociones (HSEmotion, licencia Apache-2.0)
RUTA_MODELO_EMOCIONES = "enet_b0_8_va_mtl.onnx"
URL_MODELO_EMOCIONES = ("https://github.com/av-savchenko/face-emotion-recognition/raw/main/"
                        "models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx")
# Salidas del modelo: 0 Anger, 1 Contempt, 2 Disgust, 3 Fear, 4 Happiness, 5 Neutral,
# 6 Sadness, 7 Surprise (+ valencia/arousal). Solo se usan las 6 emociones de la interfaz.
INDICES_EMOCIONES = {"Enojado": 0, "Miedo": 3, "Feliz": 4, "Neutral": 5, "Triste": 6, "Sorprendido": 7}
MARGEN_ROSTRO = 0.1          # Margen alrededor de la caja de YuNet para el clasificador
SUAVIZADO = 0.35             # Peso de la predicción nueva en el promedio móvil de probabilidades
PERIODO_CLASIFICADOR = 0.1   # Segundos entre clasificaciones (10 Hz)
PERIODO_CLASIFICADOR_VLM = 0.3  # Mientras Ollama trabaja se clasifica menos para cederle CPU
ESCALA_DETECCION = 0.5       # YuNet corre a media resolución (~4x menos cómputo)

# Paleta de colores en formato BGR para cada emoción
COLORES_EMOCIONES = {
    "Feliz": (46, 204, 113),         # Verde esmeralda
    "Triste": (220, 120, 30),        # Azul
    "Enojado": (30, 30, 230),        # Rojo intenso
    "Sorprendido": (180, 50, 180),   # Magenta / Púrpura
    "Miedo": (0, 140, 255),          # Ámbar / Naranja
    "Neutral": (160, 140, 110),      # Pizarra / Gris neutro
    "Detectando...": (200, 150, 30), # Azul acero
    "Desconocido": (120, 120, 120)   # Gris oscuro
}

# Variables globales para el hilo asíncrono de Ollama
emocion_vlm = "--"
descripcion_actual = ""
analisis_en_progreso = False
tiempo_ultimo_analisis = 0.0
tiempo_inicio_peticion = 0.0
ultima_latencia = None
estado_analisis = "Presiona 'E' para analizar"


# ------------------------------------------------------------------------------------------
# Clasificador facial (tiempo real)
# ------------------------------------------------------------------------------------------
class ClasificadorEmociones:
    """Clasificador HSEmotion (EfficientNet-B0) ejecutado con OpenCV DNN en CPU."""

    MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
    DESV = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, ruta_modelo=RUTA_MODELO_EMOCIONES):
        self.etiquetas = list(INDICES_EMOCIONES.keys())
        self._indices = list(INDICES_EMOCIONES.values())
        self._red = cv2.dnn.readNet(ruta_modelo)

    def predecir(self, rostro_bgr):
        """Devuelve un vector de probabilidades alineado con self.etiquetas."""
        rgb = cv2.cvtColor(cv2.resize(rostro_bgr, (224, 224)), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - self.MEDIA) / self.DESV
        self._red.setInput(x.transpose(2, 0, 1)[np.newaxis])
        logits = self._red.forward()[0][self._indices]
        p = np.exp(logits - logits.max())
        return p / p.sum()


def inicializar_clasificador_emociones():
    if not descargar_modelo_si_no_existe(RUTA_MODELO_EMOCIONES, URL_MODELO_EMOCIONES):
        return None
    return ClasificadorEmociones()


def detectar_rostros_rapido(frame, detector, escala=ESCALA_DETECCION):
    """Ejecuta YuNet sobre el fotograma reducido y devuelve las detecciones en coordenadas originales."""
    pequeno = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    detector.setInputSize((pequeno.shape[1], pequeno.shape[0]))
    _, faces = detector.detect(pequeno)
    if faces is not None:
        faces[:, :14] /= escala  # caja (4) + 5 landmarks (10)
    return faces


def recortar_rostro_con_margen(frame, face, margen):
    """Recorta un cuadrado centrado en el rostro con margen, dentro de los límites del frame."""
    h, w = frame.shape[:2]
    x, y, w_box, h_box = face[0:4]
    cx, cy = x + w_box / 2, y + h_box / 2
    lado = max(w_box, h_box) * (1 + 2 * margen)
    x1, y1 = int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2))
    x2, y2 = int(min(w, cx + lado / 2)), int(min(h, cy + lado / 2))
    recorte = frame[y1:y2, x1:x2]
    return recorte.copy() if recorte.size > 0 else None


# ------------------------------------------------------------------------------------------
# Ollama (descripción visual con VLM)
# ------------------------------------------------------------------------------------------
def codificar_imagen_base64(imagen):
    """
    Redimensiona el recorte facial a 224x224 y lo convierte a JPEG en base64.
    Nota: moondream re-escala internamente a 378x378 (729 tokens) sin importar este tamaño;
    224 px solo reduce el tamaño de la petición HTTP.
    """
    img_redim = cv2.resize(imagen, (224, 224), interpolation=cv2.INTER_AREA)
    _, buffer = cv2.imencode('.jpg', img_redim, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode('utf-8')


def extraer_emocion_de_respuesta(texto_ollama):
    """
    Analiza la descripción anatómica (boca, cejas, ojos) generada por el VLM.
    Sin sesgos de selección múltiple ni falsos positivos hacia 'Feliz'.
    """
    t = texto_ollama.lower().strip()

    if len(t) < 5 or t.startswith('!'):
        return 'Desconocido'

    # 1. Comprobar si no hay sonrisa o el rostro está neutro/cerrado
    no_sonrie = any(k in t for k in [
        'not smiling', 'no smile', 'without a smile', 'does not smile',
        "doesn't smile", 'unsmiling', 'straight mouth', 'closed mouth',
        'thin line for a mouth', 'thin black line', 'straight line', 'neutral expression'
    ])

    # 2. Feliz: Se detecta explícitamente una sonrisa o gesto alegre
    tiene_sonrisa = any(k in t for k in [
        'smiling', 'smile', 'smiles', 'grin', 'grinning',
        'laughing', 'cheerful', 'smiley', 'curved upwards', 'happy'
    ])
    if tiene_sonrisa and not no_sonrie:
        return 'Feliz'

    # 3. Enojado: Ceño fruncido, mirada fija, hostil o enfado
    if any(k in t for k in [
        'furrow', 'squinting', 'glare', 'glaring', 'scowl',
        'angry', 'anger', 'furious', 'rage', ' mad ', 'mad,', 'mad.', 'hostil', 'stern'
    ]):
        return 'Enojado'

    # 4. Triste: Boca hacia abajo, desánimo, tristeza o llanto
    if any(k in t for k in [
        'sad', 'sadness', 'downturn', 'downward', 'droop',
        'disappoint', 'unhappy', 'pout', 'pouting', 'cry',
        'crying', 'tears', 'grief', 'melanchol', 'downcast'
    ]):
        return 'Triste'
    if 'frown' in t and not tiene_sonrisa:
        return 'Triste'

    # 5. Sorprendido / Miedo
    if any(k in t for k in ['scared', 'afraid', 'terrifi', 'panic', 'fear']):
        return 'Miedo'
    if any(k in t for k in ['surpris', 'shock', 'wide open', 'gasp', 'open-mouthed']):
        return 'Sorprendido'

    # 6. Neutral: Por defecto ante rostros serios, descansados o inexpresivos
    return 'Neutral'


def listar_modelos_instalados():
    """Devuelve los modelos de MODELOS_OLLAMA instalados en Ollama ([] si no hay conexión)."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        nombres = {m["name"].removesuffix(":latest") for m in r.json().get("models", [])}
        return [m for m in MODELOS_OLLAMA if m in nombres]
    except requests.exceptions.RequestException:
        return []


def precargar_modelo(modelo):
    """Carga el VLM en RAM (petición sin prompt) para que la 1ra captura no pague la carga."""
    try:
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": modelo, "keep_alive": KEEP_ALIVE}, timeout=180)
    except requests.exceptions.RequestException:
        pass


def describir_rostro_con_ollama(imagen_rostro, modelo=None):
    """Envía el recorte al VLM. Devuelve (emocion_es, descripcion, metricas_ollama)."""
    modelo = modelo or MODELO_OLLAMA
    # Prompt descriptivo neutral sin nombres de emociones para eliminar el sesgo de Moondream
    payload = {
        "model": modelo,
        "prompt": "Describe the facial expression in this photo. Detail the mouth, eyes, and eyebrows.",
        "images": [codificar_imagen_base64(imagen_rostro)],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_predict": 40, "temperature": 0.1, "repeat_penalty": 1.15},
    }
    timeout_seg = 180 if modelo == "llava" else 60
    respuesta = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout_seg)
    respuesta.raise_for_status()
    datos = respuesta.json()
    descripcion = datos.get("response", "").strip().replace('\n', ' ')
    return extraer_emocion_de_respuesta(descripcion), descripcion, datos


def solicitar_emocion_a_ollama(imagen_recortada):
    """Ejecuta la petición a Ollama en un hilo separado para no congelar la cámara."""
    global emocion_vlm, descripcion_actual, analisis_en_progreso, estado_analisis, ultima_latencia

    modelo = MODELO_OLLAMA
    inicio = time.time()
    try:
        emocion_vlm, descripcion_actual, _ = describir_rostro_con_ollama(imagen_recortada, modelo)
        ultima_latencia = time.time() - inicio
        estado_analisis = f"VLM: {emocion_vlm} ({ultima_latencia:.0f}s)"
        print(f"\n[OLLAMA - {modelo.upper()}] Emocion VLM: {emocion_vlm} en {ultima_latencia:.1f}s")
        print(f"[OLLAMA] Descripcion visual: \"{descripcion_actual}\"")
    except requests.exceptions.Timeout:
        estado_analisis = f"Tiempo agotado en {modelo.upper()}"
        print(f"\n[OLLAMA] Tiempo de espera agotado. En CPU el modelo {modelo} tardó demasiado.")
    except requests.exceptions.ConnectionError:
        estado_analisis = "Sin conexion (inicia Ollama)"
        print("\n[OLLAMA] No se pudo conectar a Ollama. Asegurate de que este corriendo.")
    except requests.exceptions.HTTPError as e:
        estado_analisis = f"Error Ollama ({e.response.status_code})"
        print(f"\n[OLLAMA] Error HTTP {e.response.status_code}: {e.response.text[:200]}")
    except Exception as e:
        estado_analisis = "Error en consulta"
        print(f"\n[OLLAMA] Excepcion: {e}")
    finally:
        analisis_en_progreso = False


def lanzar_analisis_ollama(rostro):
    """Marca el análisis como en curso y lo ejecuta en un hilo daemon."""
    global analisis_en_progreso, tiempo_inicio_peticion, tiempo_ultimo_analisis
    analisis_en_progreso = True
    tiempo_inicio_peticion = time.time()
    tiempo_ultimo_analisis = tiempo_inicio_peticion
    threading.Thread(target=solicitar_emocion_a_ollama, args=(rostro,), daemon=True).start()


# ------------------------------------------------------------------------------------------
# Interfaz
# ------------------------------------------------------------------------------------------
def dibujar_etiqueta_legible(frame, texto, x, y, color_fondo, color_texto=(255, 255, 255)):
    """
    Dibuja una placa o badge con fondo de color y texto blanco con borde oscuro.
    Garantiza máxima legibilidad incluso sobre fondos completamente blancos o muy iluminados.
    """
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    escala = 0.65
    grosor = 2

    (ancho_t, alto_t), baseline = cv2.getTextSize(texto, fuente, escala, grosor)

    # Posición del badge sobre la caja del rostro (dentro de la caja si no cabe bajo la barra superior)
    y_sup = y - alto_t - 14
    if y_sup < 32:
        y_sup = max(32, y + 2)
    y_inf = y_sup + alto_t + 12
    x_der = min(frame.shape[1], x + ancho_t + 16)

    # Rectángulo con el color de la emoción
    cv2.rectangle(frame, (x, y_sup), (x_der, y_inf), color_fondo, -1)
    # Borde exterior oscuro
    cv2.rectangle(frame, (x, y_sup), (x_der, y_inf), (30, 30, 30), 1)

    # Contorno de texto negro + relleno blanco para alto contraste
    pos_texto = (x + 8, y_inf - 6)
    cv2.putText(frame, texto, pos_texto, fuente, escala, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(frame, texto, pos_texto, fuente, escala, color_texto, grosor, cv2.LINE_AA)


def obtener_memoria_proceso():
    """Retorna la memoria RAM (RSS) consumida por el proceso actual en MB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def buscar_procesos_ollama():
    """
    Procesos de Ollama: el servidor ('ollama serve') y sus hijos. El VLM vive fuera de este
    proceso, en un runner hijo del servidor (en Windows 'llama-server.exe'), que es el que
    ocupa la RAM del modelo.
    """
    procesos = {}
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower().startswith("ollama"):
            procesos[p.pid] = p
            try:
                for hijo in p.children(recursive=True):
                    procesos[hijo.pid] = hijo
            except psutil.Error:
                pass
    return list(procesos.values())


def obtener_memoria_ollama(procesos):
    """Suma la RAM (RSS) en MB de los procesos de Ollama, ignorando los que ya terminaron."""
    total = 0.0
    for p in procesos:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / (1024 * 1024)


def dibujar_texto_con_borde(img, texto, posicion, escala=0.4, color=(0, 255, 255), grosor=1):
    """
    Dibuja texto con un borde negro fino para que sea legible y discreto (igual que en T03).
    El borde se hace con copias desplazadas 1 px y el MISMO grosor: con un grosor mayor,
    OpenCV ensancha cada letra y el borde se desfasa del texto a lo largo de la línea.
    """
    x, y = posicion
    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.putText(img, texto, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor, cv2.LINE_AA)
    cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def detectar_emociones_tiempo_real(webcam_index=0):
    global analisis_en_progreso, tiempo_ultimo_analisis, tiempo_inicio_peticion
    global emocion_vlm, descripcion_actual, estado_analisis, MODELO_OLLAMA, ultima_latencia

    # Reiniciar variables de estado al iniciar cada sesión
    analisis_en_progreso = False
    emocion_vlm = "--"
    descripcion_actual = ""
    estado_analisis = "Presiona 'E' para analizar con VLM"
    tiempo_ultimo_analisis = 0.0
    tiempo_inicio_peticion = 0.0
    ultima_latencia = None

    # Inicializar detector YuNet importado de T01 y el clasificador de emociones
    detector = inicializar_detector_yunet()
    clasificador = inicializar_clasificador_emociones()
    if detector is None or clasificador is None:
        return

    # Modelos VLM instalados; se precarga el activo mientras abre la cámara
    modelos = listar_modelos_instalados()
    if not modelos:
        print("[OLLAMA] Sin conexión o sin modelos (ollama pull moondream). Solo funcionará el clasificador.")
        modelos = [MODELO_OLLAMA]
    if MODELO_OLLAMA not in modelos:
        MODELO_OLLAMA = modelos[0]
    threading.Thread(target=precargar_modelo, args=(MODELO_OLLAMA,), daemon=True).start()

    modo_automatico = False  # Análisis VLM manual con tecla 'E'
    mensaje_notificacion = f"Cargando {MODELO_OLLAMA} en memoria... La emocion se detecta en vivo"
    tiempo_notificacion = time.time() + 4.0
    probabilidades = None    # Promedio móvil de probabilidades del clasificador
    tiempo_ultima_clasificacion = 0.0

    # Telemetría: memoria base del proceso, FPS promediado y RAM de Ollama (proceso aparte)
    memoria_base = obtener_memoria_proceso()
    mem_display, delta_display, fps_display = memoria_base, 0.0, 0.0
    procesos_ollama = buscar_procesos_ollama()
    mem_ollama_display = obtener_memoria_ollama(procesos_ollama)
    tiempo_ultima_telemetria = time.time()
    tiempo_ultima_busqueda_ollama = tiempo_ultima_telemetria
    frames_ventana = 0

    cap = cv2.VideoCapture(webcam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la cámara con índice {webcam_index}.")
        return

    print(f"\n{'='*60}")
    print(f"--- T04: DETECCIÓN DE EMOCIONES (HSEmotion + {MODELO_OLLAMA.upper()}) ---")
    print(f"{'='*60}")
    print("CONTROLES:")
    print("  [E]   -> Enviar el rostro actual a Ollama (descripción visual)")
    print(f"  [M]   -> Alternar modelo VLM ({' / '.join(modelos)})")
    print("  [A]   -> Alternar análisis VLM Automatico / Manual")
    print("  [ESC] -> Salir al menu principal")
    print(f"{'='*60}\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        # Los recortes se toman del fotograma limpio, antes de dibujar cajas o texto
        frame_limpio = frame.copy()
        faces = detectar_rostros_rapido(frame_limpio, detector)

        rostro_vlm = None

        if faces is not None and len(faces) > 0:
            face = max(faces, key=lambda f: f[2] * f[3])  # Rostro más grande (más cercano)
            x, y, w_box, h_box = face[0:4].astype(int)

            # Limitar coordenadas dentro de los márgenes del frame
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + w_box), min(h, y + h_box)

            # Clasificación periódica con suavizado temporal (evita parpadeo de etiquetas)
            periodo = PERIODO_CLASIFICADOR_VLM if analisis_en_progreso else PERIODO_CLASIFICADOR
            if probabilidades is None or time.time() - tiempo_ultima_clasificacion >= periodo:
                rostro_clf = recortar_rostro_con_margen(frame_limpio, face, MARGEN_ROSTRO)
                if rostro_clf is not None:
                    p = clasificador.predecir(rostro_clf)
                    probabilidades = p if probabilidades is None else (1 - SUAVIZADO) * probabilidades + SUAVIZADO * p
                    tiempo_ultima_clasificacion = time.time()
            rostro_vlm = recortar_rostro_con_margen(frame_limpio, face, 0.2)
        else:
            probabilidades = None

        if probabilidades is not None:
            idx = int(np.argmax(probabilidades))
            emocion = clasificador.etiquetas[idx]
            color_emocion = COLORES_EMOCIONES[emocion]

            # Caja y etiqueta con el color de la emoción
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_emocion, 2)
            dibujar_etiqueta_legible(frame, f"{emocion} {probabilidades[idx]*100:.0f}%", x1, y1, color_emocion)

            # Si el modo automático está activo, consulta al VLM periódicamente
            if (modo_automatico and not analisis_en_progreso and rostro_vlm is not None
                    and (time.time() - tiempo_ultimo_analisis) >= INTERVALO_ANALISIS):
                estado_analisis = f"Analizando auto ({MODELO_OLLAMA})..."
                lanzar_analisis_ollama(rostro_vlm)

        # Construir texto de la barra inferior
        tiempo_actual = time.time()
        if analisis_en_progreso:
            texto_inferior = f"Consultando {MODELO_OLLAMA.upper()}... {tiempo_actual - tiempo_inicio_peticion:.0f}s"
            color_barra = (0, 165, 255)
        else:
            modo_str = "AUTO" if modo_automatico else "MANUAL"
            texto_inferior = f"VLM: {MODELO_OLLAMA.upper()} | Modo: {modo_str} | {estado_analisis}"
            color_barra = (0, 220, 0)

        # Telemetría actualizada cada 0.5 s para evitar parpadeos (FPS = fotogramas / tiempo de la ventana)
        frames_ventana += 1
        if tiempo_actual - tiempo_ultima_telemetria >= 0.5:
            fps_display = frames_ventana / (tiempo_actual - tiempo_ultima_telemetria)
            mem_display = obtener_memoria_proceso()
            delta_display = mem_display - memoria_base
            # El runner del modelo aparece/cambia al cargar un VLM: se re-buscan los procesos cada 5 s
            if tiempo_actual - tiempo_ultima_busqueda_ollama >= 5.0:
                procesos_ollama = buscar_procesos_ollama()
                tiempo_ultima_busqueda_ollama = tiempo_actual
            mem_ollama_display = obtener_memoria_ollama(procesos_ollama)
            tiempo_ultima_telemetria = tiempo_actual
            frames_ventana = 0

        # HUD discreto sobre la barra inferior (mismo formato que T03 + RAM del proceso de Ollama)
        texto_telemetria = (f"FPS: {fps_display:.1f} | RAM: {mem_display:.1f}MB (Delta: {delta_display:+.1f}MB)"
                            f" | Ollama: {mem_ollama_display:.0f}MB")
        dibujar_texto_con_borde(frame, texto_telemetria, (10, h - 45))

        # Barra inferior de estado (fondo oscuro de alto contraste)
        cv2.rectangle(frame, (0, h - 35), (w, h), (20, 20, 20), -1)
        cv2.putText(frame, texto_inferior, (15, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color_barra, 1, cv2.LINE_AA)

        # Barra superior con instrucciones y avisos temporales
        cv2.rectangle(frame, (0, 0), (w, 30), (30, 30, 30), -1)
        if tiempo_actual < tiempo_notificacion:
            cv2.putText(frame, mensaje_notificacion, (15, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        else:
            instruccion = f"[E] VLM | [M] Modelo: {MODELO_OLLAMA.upper()} | [A] Auto | [ESC] Salir"
            cv2.putText(frame, instruccion, (15, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("T04 - Deteccion de Emociones (Ollama)", frame)

        # Manejo de teclas del usuario
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC: Salir
            break
        elif key in (ord('e'), ord('E')):  # Tecla 'E': Captura instantánea para el VLM
            if analisis_en_progreso:
                mensaje_notificacion = "Ollama ocupado, espera a que termine..."
                tiempo_notificacion = time.time() + 2.0
                print("\n[AVISO] Ollama aún está analizando la solicitud anterior...")
            elif rostro_vlm is None:
                mensaje_notificacion = "No se detecta rostro. Centrate en la camara."
                tiempo_notificacion = time.time() + 2.0
                print("\n[AVISO] No se detecta ningún rostro para capturar.")
            else:
                estado_analisis = f"Analizando con {MODELO_OLLAMA.upper()}..."
                mensaje_notificacion = f"Capturado! Enviando a {MODELO_OLLAMA.upper()}..."
                tiempo_notificacion = time.time() + 2.5
                print(f"\n[OK] ¡Fotograma capturado! Enviando a {MODELO_OLLAMA.upper()}...")
                lanzar_analisis_ollama(rostro_vlm)
        elif key in (ord('m'), ord('M')):  # Tecla 'M': Alternar modelo VLM
            if analisis_en_progreso:
                mensaje_notificacion = "Espera a que termine el analisis para cambiar modelo"
                tiempo_notificacion = time.time() + 2.0
            elif len(modelos) > 1:
                MODELO_OLLAMA = modelos[(modelos.index(MODELO_OLLAMA) + 1) % len(modelos)]
                threading.Thread(target=precargar_modelo, args=(MODELO_OLLAMA,), daemon=True).start()
                mensaje_notificacion = f"Modelo: {MODELO_OLLAMA.upper()} (cargando en memoria...)"
                tiempo_notificacion = time.time() + 3.0
                print(f"\n[MODELO] Cambiado a: {MODELO_OLLAMA.upper()}")
        elif key in (ord('a'), ord('A')):  # Tecla 'A': Alternar modo Auto/Manual del VLM
            modo_automatico = not modo_automatico
            estado_str = "ACTIVADO" if modo_automatico else "DESACTIVADO (Manual con 'E')"
            mensaje_notificacion = f"VLM automatico: {estado_str}"
            tiempo_notificacion = time.time() + 2.5
            print(f"\n[MODO] VLM automatico {estado_str}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detectar_emociones_tiempo_real()
