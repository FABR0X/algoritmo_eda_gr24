"""Interfaz grafica (Tkinter) para el EDA (EHBSA) del TSP - Equipo 5.

La ventana permite:

* cargar una instancia TSPLIB ``.tsp`` y fijar el optimo conocido;
* ajustar todos los parametros del algoritmo;
* ejecutar el EDA en un hilo aparte, sin congelar la interfaz;
* ver la convergencia en vivo y el mejor tour al terminar;
* detener la busqueda y guardar las graficas.

Uso::

    python gui.py
"""

from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace
from typing import Optional

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from tsp import Instance, TSPLIBError, load_tsp  # noqa: E402
from tsp import viz  # noqa: E402
from tsp.eda import EDAParams, run_eda  # noqa: E402

DEFAULT_TSP = "gr24.tsp"
LOG_EVERY = 100

PARAM_FIELDS = [
    ("pop_size", "Poblacion", "Tamano de la poblacion por generacion."),
    ("max_gen", "Max. generaciones", "Limite de generaciones."),
    ("delta", "Delta", "Refuerzo / penalizacion del histograma (0, 1]."),
    ("floor", "Piso", "Piso de exploracion sumado a cada arista."),
    ("stall_limit", "Paro por estancamiento", "Generaciones sin mejora antes de detenerse."),
    ("topk", "top-k", "Mejores tours reforzados por generacion."),
    ("botk", "bot-k", "Peores tours penalizados por generacion."),
    ("init", "Valor inicial", "Valor inicial de cada entrada del histograma."),
]


class EDAApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.instance = None
        self.opt_cost = None
        self.result = None

        self._queue: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._worker = None
        self._running = False
        self._closing = False
        self._best_hist = []
        self._avg_hist = []
        self._last_draw = 0.0

        self.root.title("EDA (EHBSA) - TSP - Equipo 5")
        self.root.geometry("1180x760")
        self.root.minsize(980, 640)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_vars()
        self._build_ui()
        self._poll()

    # ------------------------------------------------------------------
    # Construccion de la interfaz
    # ------------------------------------------------------------------
    def _build_vars(self) -> None:
        d = EDAParams()
        self.vars = {}
        for key, _label, _hint in PARAM_FIELDS:
            self.vars[key] = tk.StringVar(value=str(getattr(d, key)))
        self.vars["seed"] = tk.StringVar(value="")
        self.vars["start"] = tk.StringVar(value=str(d.start + 1))

        self.var_tsp = tk.StringVar(
            value=DEFAULT_TSP if os.path.isfile(DEFAULT_TSP) else ""
        )
        self.var_opt_cost = tk.StringVar(value="")
        self.var_first_uniform = tk.BooleanVar(value=d.first_uniform)
        self.var_random_start = tk.BooleanVar(value=d.random_start)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(0, weight=1)

        left = ttk.Frame(outer)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 8))

        right = ttk.Frame(outer)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self._build_files(left)
        self._build_params(left)
        self._build_actions(left)
        self._build_plots(right)
        self._build_log(right)

    def _build_files(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Datos", padding=6)
        box.pack(fill="x", pady=(0, 6))

        ttk.Label(box, text="Instancia (.tsp)").grid(row=0, column=0, sticky="w")
        ttk.Entry(box, textvariable=self.var_tsp, width=28).grid(
            row=0, column=1, sticky="we", padx=4
        )
        ttk.Button(box, text="Examinar...", command=self._browse_tsp).grid(
            row=0, column=2
        )

        ttk.Label(box, text="Optimo conocido (costo)").grid(
            row=1, column=0, sticky="w", pady=(4, 0)
        )
        opt_entry = ttk.Entry(box, textvariable=self.var_opt_cost, width=28)
        opt_entry.grid(row=1, column=1, sticky="we", padx=4, pady=(4, 0))
        _Tooltip(
            opt_entry,
            "Costo optimo conocido (ej. 1272 para gr24). "
            "Solo se usa para calcular el gap.",
        )

        self.btn_load = ttk.Button(
            box, text="Cargar instancia", command=self._on_load
        )
        self.btn_load.grid(row=2, column=0, columnspan=3, sticky="we", pady=(6, 2))
        self.file_info = ttk.Label(box, text="Sin instancia cargada", foreground="#555")
        self.file_info.grid(row=3, column=0, columnspan=3, sticky="w")
        box.columnconfigure(1, weight=1)

    def _build_params(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Parametros", padding=6)
        box.pack(fill="x", pady=(0, 6))

        for row, (key, label, hint) in enumerate(PARAM_FIELDS):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", pady=1)
            entry = ttk.Entry(box, textvariable=self.vars[key], width=10)
            entry.grid(row=row, column=1, sticky="we", padx=4, pady=1)
            _Tooltip(entry, hint)

        row = len(PARAM_FIELDS)
        ttk.Label(box, text="Semilla (vacio = aleatoria)").grid(
            row=row, column=0, sticky="w", pady=1
        )
        seed_entry = ttk.Entry(box, textvariable=self.vars["seed"], width=10)
        seed_entry.grid(row=row, column=1, sticky="we", padx=4, pady=1)
        _Tooltip(seed_entry, "Dejar vacio para que cada corrida use entropia del sistema.")

        row += 1
        ttk.Label(box, text="Ciudad inicial (1..n)").grid(
            row=row, column=0, sticky="w", pady=1
        )
        ttk.Entry(box, textvariable=self.vars["start"], width=10).grid(
            row=row, column=1, sticky="we", padx=4, pady=1
        )

        row += 1
        ttk.Checkbutton(
            box, text="Primera arista uniforme", variable=self.var_first_uniform
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(4, 0))
        row += 1
        ttk.Checkbutton(
            box, text="Ciudad inicial aleatoria", variable=self.var_random_start
        ).grid(row=row, column=0, columnspan=2, sticky="w")

        box.columnconfigure(1, weight=1)

    def _build_actions(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Ejecucion", padding=6)
        box.pack(fill="x")

        buttons = ttk.Frame(box)
        buttons.pack(fill="x")
        self.btn_run = ttk.Button(buttons, text="Ejecutar", command=self._on_run)
        self.btn_run.pack(side="left", expand=True, fill="x")
        self.btn_stop = ttk.Button(
            buttons, text="Detener", command=self._on_stop, state="disabled"
        )
        self.btn_stop.pack(side="left", expand=True, fill="x", padx=(4, 0))
        ttk.Button(buttons, text="Guardar graficas", command=self._on_save).pack(
            side="left", expand=True, fill="x", padx=(4, 0)
        )

        self.progress = ttk.Progressbar(box, mode="determinate", maximum=1, value=0)
        self.progress.pack(fill="x", pady=(6, 4))

        self.status = ttk.Label(box, text="Listo.")
        self.status.pack(fill="x")

        self.summary_var = tk.StringVar(value="")
        ttk.Label(
            box, textvariable=self.summary_var, justify="left", anchor="w",
            font=("Consolas", 9), wraplength=360,
        ).pack(fill="x", pady=(6, 0))

    def _build_plots(self, parent: ttk.Frame) -> None:
        notebook = ttk.Notebook(parent)
        notebook.grid(row=0, column=0, sticky="nsew")

        conv_tab = ttk.Frame(notebook)
        tour_tab = ttk.Frame(notebook)
        notebook.add(conv_tab, text="Convergencia")
        notebook.add(tour_tab, text="Mejor tour")

        self.fig_conv = Figure(figsize=(7.2, 4.4), layout="constrained")
        self.ax_conv = self.fig_conv.add_subplot(111)
        self.ax_conv.set_title("Convergencia del EDA (EHBSA)")
        self.ax_conv.grid(alpha=0.3)
        self.canvas_conv = FigureCanvasTkAgg(self.fig_conv, master=conv_tab)
        self.canvas_conv.get_tk_widget().pack(fill="both", expand=True)

        self.fig_tour = Figure(figsize=(6.4, 5.6), layout="constrained")
        self.ax_tour = self.fig_tour.add_subplot(111)
        self.ax_tour.axis("off")
        self.ax_tour.set_title("Mejor tour")
        self.canvas_tour = FigureCanvasTkAgg(self.fig_tour, master=tour_tab)
        self.canvas_tour.get_tk_widget().pack(fill="both", expand=True)

    def _build_log(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Consola", padding=4)
        box.grid(row=1, column=0, sticky="we", pady=(6, 0))

        self.log = tk.Text(
            box, height=7, wrap="none", font=("Consolas", 9),
            state="disabled", background="#f7f7f7",
        )
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    # ------------------------------------------------------------------
    # Archivos
    # ------------------------------------------------------------------
    def _browse_tsp(self) -> None:
        path = filedialog.askopenfilename(
            title="Seleccionar instancia TSPLIB",
            filetypes=[("TSPLIB", "*.tsp"), ("Todos", "*.*")],
        )
        if path:
            self.var_tsp.set(path)

    def _on_load(self) -> None:
        if self._running:
            return
        self._load(silent=False)

    def _load(self, silent: bool) -> bool:
        path = self.var_tsp.get().strip()
        if not path:
            if not silent:
                messagebox.showwarning("Instancia", "Selecciona un archivo .tsp.")
            return False
        if not os.path.isfile(path):
            if not silent:
                messagebox.showerror("Instancia", f"No existe el archivo:\n{path}")
            return False
        try:
            inst = load_tsp(path)
        except (OSError, TSPLIBError) as exc:
            if not silent:
                messagebox.showerror("Error al leer la instancia", str(exc))
            return False

        self.instance = inst
        self.opt_cost = self._read_opt_cost(silent)

        self.root.title(
            f"EDA (EHBSA) - {inst.name} (n={inst.dimension}) - Equipo 5"
        )
        info = f"{inst.name}   n={inst.dimension}   {inst.edge_weight_type}"
        if inst.edge_weight_format:
            info += f"/{inst.edge_weight_format}"
        if self.opt_cost is not None:
            info += f"   optimo={inst.format_cost(self.opt_cost)}"
        self.file_info.config(text=info)
        self.result = None
        self.summary_var.set("")
        self.status.config(text="Instancia cargada.")
        return True

    # ------------------------------------------------------------------
    # Parametros
    # ------------------------------------------------------------------
    def _get_int(self, key: str, label: str, lo=None, hi=None) -> int:
        text = self.vars[key].get().strip()
        if not text:
            raise ValueError(f"'{label}' no puede estar vacio.")
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"'{label}' debe ser un numero entero.")
        if lo is not None and value < lo:
            raise ValueError(f"'{label}' debe ser >= {lo}.")
        if hi is not None and value > hi:
            raise ValueError(f"'{label}' debe ser <= {hi}.")
        return value

    def _get_float(self, key: str, label: str) -> float:
        text = self.vars[key].get().strip()
        if not text:
            raise ValueError(f"'{label}' no puede estar vacio.")
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"'{label}' debe ser un numero.")

    def _read_opt_cost(self, silent: bool) -> Optional[float]:
        text = self.var_opt_cost.get().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            if not silent:
                messagebox.showwarning(
                    "Optimo", "El optimo debe ser un numero (ej. 1272)."
                )
            return None
        if value <= 0.0:
            if not silent:
                messagebox.showwarning("Optimo", "El optimo debe ser mayor que 0.")
            return None
        return value

    def _read_params(self, n: int) -> EDAParams:
        seed_text = self.vars["seed"].get().strip()
        if seed_text:
            try:
                seed = int(seed_text)
            except ValueError:
                raise ValueError("'Semilla' debe ser un entero o quedar vacia.")
        else:
            seed = None

        start1 = self._get_int("start", "Ciudad inicial", lo=1, hi=n)

        params = EDAParams(
            pop_size=self._get_int("pop_size", "Poblacion", lo=2),
            max_gen=self._get_int("max_gen", "Max. generaciones", lo=1),
            delta=self._get_float("delta", "Delta"),
            floor=self._get_float("floor", "Piso"),
            stall_limit=self._get_int("stall_limit", "Paro por estancamiento", lo=1),
            seed=seed,
            topk=self._get_int("topk", "top-k", lo=1),
            botk=self._get_int("botk", "bot-k", lo=1),
            init=self._get_float("init", "Valor inicial"),
            first_uniform=self.var_first_uniform.get(),
            random_start=self.var_random_start.get(),
            start=start1 - 1,
        )
        params.validate()
        return params

    # ------------------------------------------------------------------
    # Ejecucion
    # ------------------------------------------------------------------
    def _on_run(self) -> None:
        if self._running:
            return
        if self.instance is None and not self._load(silent=True):
            messagebox.showwarning("Instancia", "Carga primero una instancia .tsp.")
            return
        assert self.instance is not None
        self.opt_cost = self._read_opt_cost(False)
        if self.opt_cost is None:
            if not self.var_opt_cost.get().strip():
                messagebox.showwarning(
                    "Optimo requerido",
                    "Ingresa el costo optimo conocido para ejecutar.",
                )
            return
        try:
            params = self._read_params(self.instance.dimension)
        except ValueError as exc:
            messagebox.showerror("Parametros invalidos", str(exc))
            return

        self._drain_queue()
        self._best_hist = []
        self._avg_hist = []
        self.result = None
        self._stop.clear()
        self._last_draw = 0.0
        self._running = True

        self.btn_run.config(state="disabled")
        self.btn_load.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.progress.config(maximum=params.max_gen, value=0)
        self.status.config(text="Ejecutando...")
        self.summary_var.set("")
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")
        self._append_log("Ejecutando EDA (EHBSA)...")

        self.ax_conv.clear()
        self.ax_conv.set_title("Convergencia del EDA (EHBSA)")
        self.ax_conv.grid(alpha=0.3)
        self.canvas_conv.draw_idle()
        self.ax_tour.clear()
        self.ax_tour.axis("off")
        self.ax_tour.set_title("Mejor tour")
        self.canvas_tour.draw_idle()

        self._worker = threading.Thread(
            target=self._worker_fn,
            args=(self.instance, params),
            daemon=True,
        )
        self._worker.start()

    def _worker_fn(self, instance: Instance, params: EDAParams) -> None:
        try:
            def callback(gen, best, avg):
                self._queue.put(("progress", gen, best, avg))
                if gen % 5 == 0:
                    time.sleep(0.001)

            result = run_eda(
                instance,
                params,
                callback=callback,
                stop_check=self._stop.is_set,
            )
            self._queue.put(("done", result, instance))
        except Exception as exc:  # pragma: no cover - defensive
            self._queue.put(("error", exc))

    def _on_stop(self) -> None:
        if self._running:
            self._stop.set()
            self.status.config(text="Deteniendo...")

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def _append_log(self, text: str) -> None:
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    # ------------------------------------------------------------------
    # Bucle de eventos asincrono
    # ------------------------------------------------------------------
    def _poll(self) -> None:
        try:
            while True:
                self._handle(self._queue.get_nowait())
        except queue.Empty:
            pass
        if not self._closing:
            self.root.after(80, self._poll)

    def _handle(self, event) -> None:
        kind = event[0]
        if kind == "progress":
            _, gen, best, avg = event
            self.progress.config(value=gen)
            self._best_hist.append(best)
            self._avg_hist.append(avg)
            if str(self.btn_stop.cget("state")) == "disabled":
                self.btn_stop.config(state="normal")
            now = time.monotonic()
            if now - self._last_draw >= 0.25:
                self._last_draw = now
                self._draw_live()
            self.status.config(
                text=f"Generacion {gen} - mejor {Instance.format_cost(best)}"
            )
            if gen % LOG_EVERY == 0:
                self._append_log(
                    f"gen {gen:5d}  mejor {Instance.format_cost(best):>8}  "
                    f"promedio {avg:10.2f}"
                )
        elif kind == "done":
            _, result, instance = event
            self._finish(result, instance)
        elif kind == "error":
            _, exc = event
            self._running = False
            self.btn_run.config(state="normal")
            self.btn_load.config(state="normal")
            self.btn_stop.config(state="disabled")
            self.status.config(text="Error.")
            self._append_log(f"Error: {exc}")
            messagebox.showerror("Error durante la ejecucion", str(exc))

    def _draw_live(self) -> None:
        live = SimpleNamespace(
            history_best=self._best_hist,
            history_avg=self._avg_hist,
        )
        viz.draw_convergence(
            self.ax_conv, live, self.opt_cost,
            title="Convergencia del EDA (EHBSA)",
        )
        self.canvas_conv.draw_idle()

    def _finish(self, result, instance: Instance) -> None:
        self._running = False
        self.result = result
        self.btn_run.config(state="normal")
        self.btn_load.config(state="normal")
        self.btn_stop.config(state="disabled")
        if not self._stop.is_set():
            self.progress.config(
                maximum=max(1, result.generations),
                value=result.generations,
            )
        else:
            self.progress.config(value=result.generations)

        viz.draw_convergence(
            self.ax_conv, result, self.opt_cost,
            title="Convergencia del EDA (EHBSA)",
        )
        if result.best_tour:
            viz.draw_tour(
                self.ax_tour, instance, result.best_tour,
                title=f"Mejor tour ({instance.format_cost(result.best_cost)})",
            )
        self.canvas_conv.draw_idle()
        self.canvas_tour.draw_idle()

        lines = [
            f"Instancia   : {instance.name} (n={instance.dimension})",
            f"Mejor costo : {instance.format_cost(result.best_cost)}",
        ]
        if self.opt_cost is not None:
            gap = 100.0 * (result.best_cost - self.opt_cost) / self.opt_cost
            lines.append(
                f"Optimo      : {instance.format_cost(self.opt_cost)}  "
                f"(gap {gap:+.2f}%)"
            )
        lines.append(f"Generaciones: {result.generations}")
        lines.append(f"Tiempo      : {result.elapsed:.2f} s")
        seed_txt = (
            "aleatoria" if result.params.seed is None else result.params.seed
        )
        lines.append(f"Semilla     : {seed_txt}")
        if result.best_tour:
            lines.append(
                "Tour (1-index): " + " ".join(str(c + 1) for c in result.best_tour)
            )
        self.summary_var.set("\n".join(lines))
        estado = "Detenido" if self._stop.is_set() else "Listo"
        self._append_log(
            f"{estado}: mejor {instance.format_cost(result.best_cost)} en "
            f"{result.generations} generaciones ({result.elapsed:.1f} s)."
        )
        self.status.config(
            text="Detenido." if self._stop.is_set() else "Listo."
        )

    # ------------------------------------------------------------------
    # Guardado / cierre
    # ------------------------------------------------------------------
    def _on_save(self) -> None:
        if self.result is None or self.instance is None:
            messagebox.showinfo("Guardar", "Primero ejecuta el algoritmo.")
            return
        folder = filedialog.askdirectory(title="Carpeta destino")
        if not folder:
            return
        base = (self.instance.name or "tsp").replace(" ", "_")
        try:
            viz.plot_convergence(
                self.result, self.opt_cost,
                os.path.join(folder, f"{base}_convergence.png"),
                title=f"Convergencia EDA - {self.instance.name}",
            )
            viz.plot_tour(
                self.instance, self.result.best_tour,
                os.path.join(folder, f"{base}_tour.png"),
                title=(
                    f"Mejor tour ({self.instance.format_cost(self.result.best_cost)})"
                    f" - {self.instance.name}"
                ),
            )
        except Exception as exc:  # pragma: no cover - defensive
            messagebox.showerror("Guardar", str(exc))
            return
        messagebox.showinfo("Guardar", f"Graficas guardadas en:\n{folder}")

    def _on_close(self) -> None:
        self._closing = True
        self._stop.set()
        self.root.destroy()


class _Tooltip:
    """Tooltip sencillo para los campos de parametros."""

    def __init__(self, widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self._tip = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def _show(self, _event=None) -> None:
        if self._tip is not None:
            return
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self._tip, text=self.text, justify="left",
            background="#ffffe0", relief="solid", borderwidth=1,
            font=("Segoe UI", 8), wraplength=240,
        ).pack()

    def _hide(self, _event=None) -> None:
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


def main() -> None:
    root = tk.Tk()
    EDAApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
