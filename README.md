# Detector de regímenes de la TRM

Esta rama (`forecast`) es una versión reducida del proyecto: solo tiene lo necesario para **correr**
el modelo sobre datos reales de la TRM (la tasa de cambio del peso colombiano) y ver los resultados en
gráficas. No tiene el material de aprendizaje, las pruebas automatizadas ni la bitácora de decisiones del
proyecto de investigación — eso vive en la rama `master`. Sí se conserva
[`docs/10_MATHEMATICAL_FOUNDATIONS.md`](docs/10_MATHEMATICAL_FOUNDATIONS.md), la referencia matemática de
cada algoritmo usado, para quien quiera entender el modelo por dentro (algunos de sus enlaces internos
apuntan a otros documentos que solo existen en `master`).

## ¿Qué hace esto?

El modelo lee el historial diario de la TRM y detecta automáticamente dos "regímenes" del mercado:

- **Baja volatilidad**: días en los que la TRM se mueve poco.
- **Alta volatilidad**: días en los que la TRM se mueve mucho (crisis, choques externos, etc.).

No predice el valor futuro exacto de la TRM. Lo que hace es identificar, día por día (incluyendo el más
reciente disponible en los datos), **en qué régimen está el mercado y con qué probabilidad**. Eso ya es
útil como señal: saber si hoy el mercado se comporta como en un periodo tranquilo o como en uno de
crisis.

Por dentro usa un **Hidden Markov Model (HMM)**: un modelo estadístico estándar para detectar estados
ocultos (los regímenes) a partir de una serie observada (los retornos diarios de la TRM).

## Qué vas a obtener

Al correr los scripts (ver abajo) se generan gráficas en `examples/output/`:

| Archivo | Qué muestra |
|---|---|
| `trm_regimes.png` | La TRM a través del tiempo, sombreada en rojo cuando el modelo detecta alta volatilidad, más la probabilidad día a día de estar en ese régimen. |
| `trm_student_t_regimes.png` | Lo mismo, pero con una versión del modelo un poco más precisa estadísticamente (ver "Los dos modelos" abajo). |
| `regime_distribution_comparison.png` | Gráfica de apoyo (más técnica) que justifica por qué el segundo modelo ajusta mejor. Opcional. |

## 1. Requisitos

- Tener **Python 3.10 o superior** instalado. Para revisar, abre una terminal y escribe:
  ```bash
  python3 --version
  ```
  Si no lo tienes, descárgalo de [python.org/downloads](https://www.python.org/downloads/).
- Una terminal (Terminal en Mac/Linux, PowerShell o CMD en Windows).

## 2. Instalación (se hace una sola vez)

Abre una terminal, ubícate dentro de esta carpeta del proyecto y ejecuta:

**Mac / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Esto crea un entorno aislado (`.venv`) e instala las librerías necesarias (numpy, scipy, pandas,
matplotlib, hmmlearn). Solo se hace una vez; después solo necesitas "activar" el entorno cada vez que
abras una terminal nueva (el paso de `source .venv/bin/activate` / `.venv\Scripts\Activate.ps1`).

## 3. Cómo correrlo

Con el entorno activado (paso anterior), desde la carpeta del proyecto:

```bash
python3 examples/analyze_trm_regimes.py
```

Esto imprime en la terminal los parámetros de cada régimen (volatilidad, cuánto dura en promedio cada
uno) y qué tan bien coinciden con crisis conocidas (2008, 2014-2015, COVID-19). Al final guarda
`examples/output/trm_regimes.png`.

Para la versión con el modelo más preciso (Student-t):
```bash
python3 examples/compare_trm_gaussian_vs_student_t.py
```

Para la gráfica de apoyo (opcional, más técnica):
```bash
python3 examples/compare_regime_distributions.py
```

Para ver las imágenes generadas:
```bash
open examples/output/trm_regimes.png          # macOS
# o simplemente ábrelas desde el explorador de archivos en examples/output/
```

## 4. Los dos modelos, en corto

El proyecto incluye dos variantes del mismo modelo, ambas ya entrenadas sobre el histórico completo de
la TRM cada vez que corres el script (esto toma segundos, no minutos):

- **Gaussiano** (`analyze_trm_regimes.py`): más simple y estándar.
- **Student-t** (`compare_trm_gaussian_vs_student_t.py`): una versión propia del proyecto que asume que
  los movimientos extremos son un poco más frecuentes de lo que asume el modelo Gaussiano (lo cual es
  cierto en series financieras reales). Según la métrica AIC (una forma estándar de comparar qué tan bien
  ajusta cada modelo penalizando la complejidad), este modelo describe mejor los datos.

Si solo vas a correr uno, corre `compare_trm_gaussian_vs_student_t.py`.

## 5. Cómo modificarlo (sin tocar la matemática)

Todo lo editable está en `examples/*.py`. Abre el archivo con cualquier editor de texto y busca estas
líneas:

- **Número de regímenes.** Por defecto son 2 (baja/alta volatilidad). Busca `n_components=2` y cámbialo,
  por ejemplo, a `n_components=3` para que el modelo intente distinguir tres niveles de volatilidad.
- **Periodos de crisis a verificar** (solo en `analyze_trm_regimes.py`). Busca el diccionario
  `known_events` y agrega o cambia rangos de fechas:
  ```python
  known_events = {
      "Mi periodo de interés": ("2022-01-01", "2022-06-30"),
      ...
  }
  ```
- **Qué archivo de datos usa.** Busca la línea `load_trm_log_returns("data/raw/trm.csv")` — si quieres
  correrlo sobre otro archivo de datos, cambia la ruta ahí (debe tener las mismas columnas, ver abajo).

Después de cualquier cambio, vuelve a correr el script; no hay que reinstalar nada.

## 6. Actualizar los datos

`data/raw/trm.csv` ya viene con el histórico completo de la TRM hasta el **31 de julio de 2026**. Si en
el futuro quieres actualizarlo con datos más recientes:

1. Ve al portal de datos abiertos del gobierno colombiano, [datos.gov.co](https://www.datos.gov.co), y
   busca el conjunto de datos de la TRM (identificador `32sa-8pi3` en su API).
2. Descarga el CSV actualizado.
3. Reemplaza `data/raw/trm.csv`, asegurándote de que conserve estas cuatro columnas:
   `"valor"`, `"unidad"`, `"vigenciadesde"`, `"vigenciahasta"`.

No hace falta ningún otro cambio: los scripts vuelven a calcular todo automáticamente con el archivo
nuevo la próxima vez que los corras.

## 7. Estructura del proyecto

```
data/raw/trm.csv         — el dataset: histórico diario de la TRM
docs/10_MATHEMATICAL_FOUNDATIONS.md — la matemática detrás del modelo, para quien quiera profundizar
examples/                — los scripts que corres (ver arriba)
examples/output/         — las gráficas que se generan (se crean solas, no vienen incluidas)
src/bayesian_regime_detector/ — el código del modelo (no hace falta tocarlo para usar el proyecto)
```

## 8. Problemas comunes

- **`python3: command not found`** → Instala Python desde [python.org](https://www.python.org/downloads/)
  y vuelve a abrir la terminal.
- **`ModuleNotFoundError: No module named 'bayesian_regime_detector'`** → Te faltó activar el entorno
  (`source .venv/bin/activate`) o correr `pip install -e .` (paso 2).
- **La terminal dice `(.venv)` al inicio de la línea** → Buena señal, significa que el entorno está
  activado correctamente.
- **Quiero entender la matemática del modelo** → Revisa
  [`docs/10_MATHEMATICAL_FOUNDATIONS.md`](docs/10_MATHEMATICAL_FOUNDATIONS.md). Ábrelo con la vista previa
  de Markdown de VS Code (`Cmd+Shift+V`) para que las fórmulas se vean bien.
- **Quiero ver todo el proceso de construcción paso a paso, las decisiones de diseño y las pruebas**
  → Eso vive en la rama `master` de este repositorio, no en esta rama.
