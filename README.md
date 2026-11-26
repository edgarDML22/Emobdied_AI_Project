# Embodied AI Project - Sesión 2

Proyecto de **Embodied AI & Visión Computacional** enfocado en detección facial ultra ligera, extracción e indexación de embeddings faciales en base de datos vectorial (**ChromaDB**), reconocimiento facial con telemetría de recursos en tiempo real y clasificación de emociones en tiempo real (HSEmotion) con descripción visual mediante Modelos de Visión y Lenguaje (**VLM**) locales con **Ollama**.

---

## 📋 Estructura del Proyecto

```text
Embodied_AI_Project/
│
├── requirements.txt                   # Dependencias del proyecto
├── README.md                          # Guía de instalación y uso
├── bd_vectores/                       # Base de datos persistente ChromaDB (generada en T02)
│
├── face_detection_yunet_2023mar.onnx  # Modelo detector (auto-descargado en la 1ra ejecución)
├── face_recognition_sface_2021dec.onnx# Modelo reconocedor (auto-descargado en la 1ra ejecución)
│
└── src/
    ├── session_1/                     # Ejercicios y fundamentos de la Sesión 1
    └── session_2/                     # Códigos de la Sesión 2 (Embodied AI & ChromaDB)
        ├── session2.py                # Menú interactivo principal
        ├── t01_deteccion_rostros.py   # T01: Detección facial con YuNet
        ├── t02_registrar_rostro.py    # T02: Registro de embeddings en ChromaDB
        ├── t03_reconocimiento_facial.py # T03: Reconocimiento con ChromaDB y Telemetría
        ├── t04_deteccion_emociones.py # T04: Clasificación de emociones con Ollama
        └── visualizar_bd.py           # Utilidad para inspeccionar la colección ChromaDB
```

---

## 🚀 Guía de Inicio Rápido (Setup desde Git Clone)

Sigue estos pasos para clonar y ejecutar el proyecto desde cero:

### 1. Clonar el repositorio

```bash
git clone https://github.com/<TU_USUARIO>/Embodied_AI_Project.git
cd Embodied_AI_Project
```

### 2. Crear y activar el entorno virtual (Python 3.10+)

Se recomienda aislar el entorno mediante `venv`:

**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**En Linux / macOS (Bash/Zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar librerías y dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Librerías principales:**
> - `opencv-python`: Inferencia DNN de visión y captura de webcam.
> - `chromadb`: Base de datos vectorial persistente para indexación HNSW (distancia coseno).
> - `psutil`: Telemetría del sistema (RAM y consumo de proceso en MB).
> - `requests`: Cliente HTTP para la API local de inferencia de Ollama.
> - `numpy`, `ultralytics`, `pygrabber`.

---

## 🧠 Modelos y Auto-descarga

### Modelos de Visión ONNX (OpenCV Zoo)
**¡No requieres descargar manualmente los archivos `.onnx`!**
Los scripts cuentan con rutinas de auto-descarga:
1. **YuNet (`face_detection_yunet_2023mar.onnx`)**: Detector facial ultra ligero. Si no existe localmente, `t01_deteccion_rostros.py` lo descargará automáticamente desde el repositorio oficial de OpenCV Zoo la primera vez que se ejecute.
2. **SFace (`face_recognition_sface_2021dec.onnx`)**: Extractor de embeddings faciales de 128 dimensiones. `t03_reconocimiento_facial.py` lo descargará automáticamente en su primera ejecución.
3. **HSEmotion (`enet_b0_8_va_mtl.onnx`, 16 MB)**: Clasificador de expresiones faciales (EfficientNet-B0 entrenado en AffectNet, [av-savchenko/face-emotion-recognition](https://github.com/av-savchenko/face-emotion-recognition)). `t04_deteccion_emociones.py` lo descarga en su primera ejecución.

### Modelos de Lenguaje y Visión (Ollama VLM) — *Requerido solo para T04*
Para la tarea de **Detección de Emociones (T04)** se utiliza un Modelo de Lenguaje de Visión (VLM) ejecutado en local:

1. Instala Ollama desde [ollama.com](https://ollama.com).
2. Descarga el modelo liviano recomendado (**Moondream 1.8B**, optimizado para CPU):
   ```bash
   ollama pull moondream
   ```
3. *(Opcional)* Si cuentas con tarjeta gráfica dedicada (GPU) y deseas mayor resolución descriptiva, puedes descargar **LLaVA 7B**:
   ```bash
   ollama pull llava
   ```
4. Asegúrate de que el servicio de Ollama esté ejecutándose en segundo plano (`http://localhost:11434`).

---

## 🎮 Ejecución

> [!IMPORTANT]
> Ejecuta siempre los scripts **desde la carpeta raíz** del proyecto (`Embodied_AI_Project/`) para que los modelos `.onnx` y la base de datos vectorial `./bd_vectores/` se ubiquen correctamente.

### Menú Interactivo Principal:
```bash
python src/session_2/session2.py
```

Al iniciar verás el siguiente menú en consola:
```text
=============================================
=== MENÚ SESIÓN 2 - EMBODIED AI (CHROMADB) ===
=============================================
1. T01: Detección de Rostros (YuNet)
2. T02: Registrar Nuevo Rostro (ChromaDB)
3. T03: Reconocimiento con TELEMETRÍA (ChromaDB)
4. T04: Detección de Emociones (Ollama)
5. Salir
=============================================
```

---

## 📌 Descripción de las Tareas (Sesión 2)

### 1. T01: Detección de Rostros (YuNet)
- **Objetivo:** Inferencia de alta velocidad sobre webcam utilizando la arquitectura liviana YuNet en OpenCV DNN.
- **Salida:** Muestra la caja delimitadora (bounding box) y el índice de confianza sobre el rostro detectado. Presiona `ESC` para salir.

### 2. T02: Registrar Nuevo Rostro en ChromaDB
- **Objetivo:** Creación y persistencia de base de datos vectorial local (`./bd_vectores`).
- **Flujo:** 
  1. Solicita el nombre del usuario por consola.
  2. Detecta el rostro con YuNet y lo alinea.
  3. Extrae embeddings de 128 dimensiones con SFace cada 0.1 segundos hasta completar 150 muestras.
  4. Almacena las muestras en la colección `rostros` en ChromaDB con metadata asociada. Presiona `ESC` para cancelar anticipadamente.

### 3. T03: Reconocimiento Facial con Telemetría
- **Objetivo:** Búsqueda del vecino más cercano en ChromaDB en tiempo real con monitoreo de rendimiento.
- **Métricas HUD:**
  - **Identidad & Similitud:** Umbral de distancia coseno calibrado para identificar al usuario o marcarlo como *Desconocido*.
  - **Telemetría discreta:** Muestra en pantalla **FPS**, consumo de memoria **RAM (RSS en MB)** y el **Delta de memoria** desde el arranque.

### 4. T04: Detección de Emociones con Ollama VLM
- **Objetivo:** Clasificación de emociones en tiempo real + descripción visual del rostro con un VLM local (Ollama) en un hilo secundario, sin congelar la webcam.
- **Arquitectura híbrida:**
  - **Emoción en vivo (HSEmotion):** clasificador facial dedicado (~30 ms por rostro en CPU) con suavizado temporal. Muestra la emoción y su confianza sobre la caja del rostro.
  - **Descripción VLM (Ollama):** al presionar `E`, el recorte del rostro se envía a `moondream`, que devuelve una descripción de boca, ojos y cejas y su propia lectura de la emoción (`VLM: ...` en la barra inferior). El modelo se precarga al abrir T04 y se mantiene en memoria (`keep_alive`).
- **Telemetría en pantalla** (sobre la barra inferior, mismo formato que T03, se actualiza cada 0.5 s):
  `FPS: 20.2 | RAM: 109.2MB (Delta: +38.3MB) | Ollama: 2273MB`
  - **FPS:** fotogramas procesados por segundo (detección + clasificación + dibujo).
  - **RAM / Delta:** memoria (RSS) del proceso de Python y su incremento desde que se abrió T04.
  - **Ollama:** RAM del servidor de Ollama y sus procesos hijos. El VLM **no** se ejecuta dentro del proceso de Python, sino en un *runner* aparte (`llama-server.exe` en Windows), por lo que su memoria se reporta por separado. Sube de ~150 MB a ~2.2 GB cuando se carga `moondream`.
- **Controles interactivos de ventana:**
  - **`[E]`**: Envía el rostro actual a Ollama para su descripción.
  - **`[M]`**: Alterna entre los modelos VLM instalados (`moondream` ~20 s en CPU, `llava` ~60 s).
  - **`[A]`**: Alterna el análisis VLM Automático (cada 3 s tras terminar el anterior) y Manual (tecla `E`).
  - **`[ESC]`**: Vuelve al menú principal.

#### Justificación técnica: por qué la emoción no la decide el LLM

T04 se planteó originalmente para que un **modelo de visión y lenguaje (VLM) local** clasificara la emoción de cada captura. Con el hardware disponible no es posible obtener una respuesta en menos de **~20–23 segundos por imagen**, aunque se use el VLM más ligero disponible en Ollama, y además la precisión resultó baja. Por eso la emoción en vivo la decide un clasificador dedicado y el VLM se conserva como descripción complementaria.

**Equipo de pruebas:** Intel Core i5-1135G7 (4 núcleos / 8 hilos, laptop), 16 GB RAM, gráficos integrados Intel Iris Xe. Ollama no puede usar la Iris Xe (solo acelera GPUs NVIDIA/AMD/Apple compatibles), así que toda la inferencia corre en CPU (`ollama ps` → `100% CPU`).

**1. ¿En qué se van los ~20 s?** Desglose medido con las métricas de Ollama para `moondream` (1.8B parámetros: LLM Phi-2 de 1.4B + codificador de visión SigLIP de 0.45B):

| Etapa | Tokens | Tiempo |
|---|---|---|
| Carga del modelo en RAM (solo la 1ra vez; ahora se precarga) | — | ~4 s |
| Codificar la imagen + evaluar el prompt | 754 (729 son de la imagen) | **~15–17 s** |
| Generar la respuesta | 40 | ~2–3 s |
| **Total por captura** | | **~20–23 s** |

**2. Por qué un modelo "ligero" no lo resuelve:**
- **La imagen cuesta mucho más que el texto.** Un VLM no "ve" la foto directamente: la divide en parches y convierte cada uno en un token. Moondream siempre re-escala la imagen a 378×378 px, lo que produce **729 tokens**, y cada uno debe pasar por todas las capas del LLM. Es como procesar un texto de ~550 palabras en cada captura, aunque la pregunta sea de una sola línea.
- **Reducir la foto no ayuda.** Enviar el recorte a 224×224 px o a 96×96 px da los mismos 729 tokens, porque el modelo la re-escala internamente.
- **El prompt solo afecta la generación (~3 s de ~20 s).** Pedir una sola palabra en lugar de una descripción ahorra unos 2 s. Los ~16 s de la imagen son un costo fijo.
- **El cuello de botella es el cómputo de la CPU.** Evaluar el prompt requiere aproximadamente 2 × parámetros × tokens ≈ 2 × 1.4×10⁹ × 754 ≈ **2.1 billones de operaciones** para el LLM, más ~0.6 billones para el codificador de visión. A la velocidad efectiva medida (~170 GFLOPS, ~47 tokens/s), eso equivale a ~16 s. Una GPU dedicada tiene decenas de veces más capacidad de cómputo y ancho de memoria, y bajaría este paso a menos de 1 s.
- **Otros VLM "pequeños" son más lentos en CPU**, porque generan todavía más tokens por imagen:

  | Modelo (Ollama) | Tokens por imagen | Tiempo por captura (CPU) |
  |---|---|---|
  | `moondream` (1.8B) | 729 | ~20–23 s |
  | `qwen3-vl:2b` | ~1000 (fijo, sin importar el tamaño de la foto) | ~45 s, y además no permite desactivar el modo de razonamiento |
  | `qwen2.5vl:3b` | ~1000 | ~75 s |
  | `llava` (7B) | 576 | ~50–60 s |

**3. La precisión tampoco compensa la espera.** Con 30 fotos etiquetadas (6 emociones), moondream acertó **12/30 (40 %)**. Cuando se nombran las emociones en el prompt, responde "happy" casi siempre; cuando se le pide una descripción libre, suele hablar del cabello o los aretes antes que del rostro, y a veces devuelve texto sin sentido. La misma foto puede recibir respuestas distintas entre capturas.

**4. Solución adoptada.** Un clasificador de expresiones faciales entrenado específicamente para esta tarea (HSEmotion, EfficientNet-B0, ~4M parámetros y ~0.4 GFLOP por rostro: miles de veces menos cómputo que el VLM):

| Método | Aciertos (90 fotos: AffectNet, CK+, RAF-DB) | Tiempo por rostro |
|---|---|---|
| VLM `moondream` (diseño original) | 40 % (12/30, set AffectNet) | ~20–23 s |
| Clasificador HSEmotion | **~72 % (65/90)** | **~30 ms** |

El VLM se mantiene en T04 como **complemento descriptivo** (tecla `E`): sigue siendo útil para obtener una explicación en lenguaje natural de boca, ojos y cejas, donde esperar ~20 s es aceptable. Con una GPU dedicada (NVIDIA con CUDA), el diseño original de clasificar con el VLM sería viable.

---

## 🛠️ Resolución de Problemas Frecuentes

- **Error al abrir la cámara (`cv2.VideoCapture`)**:
  - Si tu equipo tiene varias cámaras (ej. cámara integrada y cámara web USB), modifica el índice `webcam_index=0` a `1` en `session2.py` o en la llamada de la función.
  - En Windows se utiliza el backend `cv2.CAP_DSHOW` para evitar bloqueos de captura.
- **Error: "La colección 'rostros' en ChromaDB está vacía"**:
  - Debes registrar al menos un usuario ejecutando primero la opción **T02** antes de iniciar el reconocimiento en **T03**.
- **Error: "Sin conexión (inicia Ollama)" en T04**:
  - Inicia la aplicación de Ollama en tu equipo o ejecuta `ollama serve` en una terminal independiente.
