# Algoritmo EDA (EHBSA) para el TSP - gr24

Proyecto final de la materia de Tópicos de Tecnologías Modernas de la Información.

Equipo 5:

- Jiménez Martín Juan Pablo
- Beltrán Arroyo Fernando
- López Matamoros Alejandro
- Rodríguez Herrera Fabián

## Descripción

Implementación de un algoritmo de estimación de distribuciones (EDA), en su variante **Edge Histogram Based Sampling Algorithm (EHBSA)**, para resolver el problema del agente viajero simétrico (TSP) sobre la instancia `gr24`.

El programa incluye:

- una interfaz de línea de comandos (`cli.py`);
- una interfaz gráfica en Tkinter (`gui.py`);
- visualización de la convergencia y del mejor tour;
- lectura de archivos TSPLIB (`gr24.tsp`) y del tour óptimo de referencia (`gr24.opt.tour`).

## Requisitos

- Python 3.12 o superior.
- Probado con Python 3.14.7, `numpy==2.5.3` y `matplotlib==3.11.2`.
- Tkinter para la interfaz gráfica (incluido normalmente con Python en Windows).

## Instalación en Windows

1. Clona el repositorio.
2. Haz doble clic en `requiremtes_windows.bat`.
3. El script crea el entorno `.venv` dentro del proyecto e instala las dependencias de `requirements.txt`.
4. Al terminar, usa `run_gui.bat` para abrir la interfaz gráfica o `run.bat` para ejecutar el CLI.

`requirements.txt` no se ejecuta con doble clic; Windows lo abre como texto. El instalador automatizado es `requiremtes_windows.bat`.

## Instalación en otros sistemas

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Linux, si Tkinter no está disponible, instálalo con el gestor de paquetes de tu distribución. Por ejemplo, en Debian/Ubuntu:

```bash
sudo apt install python3-tk
```

## Ejecución

### Interfaz gráfica

```bash
python gui.py
```

En Windows también puedes usar `run_gui.bat`.

En la GUI es obligatorio indicar el costo óptimo conocido antes de ejecutar. Para `gr24` el valor es `1272`.

### Línea de comandos

```bash
python cli.py gr24.tsp --opt gr24.opt.tour
```

En Windows también puedes usar `run.bat`.

Las gráficas y el resumen se guardan automáticamente en `results/`.

## Estructura del proyecto

```text
.
├── cli.py
├── gui.py
├── tsp/
│   ├── __init__.py
│   ├── eda.py
│   ├── instance.py
│   ├── parser.py
│   └── viz.py
├── gr24.tsp
├── gr24.opt.tour
├── requirements.txt
├── requiremtes_windows.bat
├── run.bat
└── run_gui.bat
```

La carpeta `results/` se genera al ejecutar el programa y no forma parte del repositorio.

## Notas

- El algoritmo usa `seed=None` por defecto; cada ejecución es aleatoria.
- El tour mostrado conserva el inicio y la orientación del mejor tour encontrado, por lo que el mismo ciclo puede aparecer rotado o invertido entre ejecuciones.
- Los archivos `gr24.tsp` y `gr24.opt.tour` pertenecen a la colección TSPLIB y se incluyen únicamente para reproducir la práctica.
