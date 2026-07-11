from __future__ import annotations
import os
import subprocess
import sys
import threading
from tkinter import ttk, filedialog, messagebox
import tkinter as tk


class App:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("2D → 3D Character")
        self.root.geometry("600x520")
        self._viewer_proc: subprocess.Popen | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        row = 0

        ttk.Label(self.root, text="Source Image (T-Pose):", font=("", 10, "bold")).grid(row=row, column=0, sticky="w", padx=8, pady=4)
        row += 1
        self.rest_path = tk.StringVar()
        ttk.Entry(self.root, textvariable=self.rest_path, width=55).grid(row=row, column=0, padx=8, pady=2, sticky="ew")
        ttk.Button(self.root, text="Browse...", command=self._browse_rest).grid(row=row, column=1, padx=4, pady=2)
        row += 1

        ttk.Label(self.root, text="Animation:", font=("", 10, "bold")).grid(row=row, column=0, sticky="w", padx=8, pady=8)
        row += 1
        self.clip_var = tk.StringVar(value="idle")
        ttk.Combobox(self.root, textvariable=self.clip_var, values=["idle", "walk", "run"], width=12, state="readonly").grid(row=row, column=0, sticky="w", padx=16, pady=2)
        row += 1

        ttk.Label(self.root, text="Output:", font=("", 10, "bold")).grid(row=row, column=0, sticky="w", padx=8, pady=8)
        row += 1
        self.out_path = tk.StringVar(value="poses/unity/character.glb")
        ttk.Entry(self.root, textvariable=self.out_path, width=55).grid(row=row, column=0, padx=8, pady=2, sticky="ew")
        ttk.Button(self.root, text="Browse...", command=self._browse_output).grid(row=row, column=1, padx=4, pady=2)
        row += 1

        row += 1
        btn_frame = ttk.Frame(self.root)
        btn_frame.grid(row=row, column=0, columnspan=3, pady=12)
        self.export_btn = ttk.Button(btn_frame, text="Generate", command=self._export, width=20)
        self.export_btn.pack(side="left", padx=4)
        ttk.Button(btn_frame, text="View Last", command=self._view_last).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Kill Viewer", command=self._kill_viewer).pack(side="left", padx=4)
        row += 1

        self.status_text = tk.Text(self.root, height=14, width=80, state="disabled", font=("Consolas", 9))
        self.status_text.grid(row=row, column=0, columnspan=3, padx=8, pady=8)

        self.last_export: str | None = None

        self.root.columnconfigure(0, weight=1)

    def _log(self, msg: str) -> None:
        self.status_text.config(state="normal")
        self.status_text.insert("end", msg + "\n")
        self.status_text.see("end")
        self.status_text.config(state="disabled")
        self.root.update()

    def _browse_rest(self) -> None:
        path = filedialog.askopenfilename(title="Select T-Pose Image", filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.rest_path.set(path)

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(title="Save As", defaultextension=".glb", filetypes=[("GLB files", "*.glb")])
        if path:
            self.out_path.set(path)

    def _export(self) -> None:
        rest = self.rest_path.get()
        if not rest or not os.path.exists(rest):
            messagebox.showerror("Error", "Please select a valid source image")
            return
        self.export_btn.config(state="disabled")
        self._log("Starting export...")
        threading.Thread(target=self._run_export, daemon=True).start()

    def _run_export(self) -> None:
        try:
            from .main import run_animation_pipeline

            from .character_analyzer import analyze_character
            dna = analyze_character(image_path=self.rest_path.get())
            self._log("  DNA auto-analyzed from rest image")

            result = run_animation_pipeline(
                rest_path=self.rest_path.get(),
                frame_paths=None,
                output=self.out_path.get(),
                build_mesh=True,
                fmt="glb",
                builtin_clip=self.clip_var.get(),
                animation_name=self.clip_var.get().capitalize(),
                character_dna=dna,
                source_image_path=self.rest_path.get(),
                global_scale=1.0,
                symmetric=True,
                thickness_ratio=0.08,
                use_heat_skinning=False,
                lrm_backend="sf3d",
            )
            self.last_export = result.get("output_path", self.out_path.get())
            self._log(f"  Exported: {self.last_export}")
            self._log(f"  Bones: {result.get('rest_bones', '?')}")
            self._log(f"  Frames: {result.get('frames', '?')}")
            self._log(f"  Mesh: yes")

            topology = result.get("topology")
            if topology:
                self._log(f"  Symmetry: {topology.get('status', '?')}  L:{topology.get('left_count',0)} R:{topology.get('right_count',0)} M:{topology.get('middle_count',0)}")
                if topology.get("errors"):
                    for e in topology["errors"]:
                        self._log(f"    {e}")

            self._launch_preview(self.last_export)
        except Exception as e:
            self._log(f"ERROR: {e}")
            import traceback
            self._log(traceback.format_exc())
            messagebox.showerror("Export Failed", str(e))
        finally:
            self.root.after(0, lambda: self.export_btn.config(state="normal"))

    def _launch_preview(self, path: str) -> None:
        self._kill_viewer()
        try:
            self._viewer_proc = subprocess.Popen(
                [sys.executable, "-m", "rigging_engine.viewer", path, "--reload"],
                shell=True,
            )
            self._log("  Viewer launched")
        except Exception as e:
            self._log(f"  Failed to launch viewer: {e}")

    def _kill_viewer(self) -> None:
        if self._viewer_proc is not None:
            try:
                self._viewer_proc.kill()
            except Exception:
                pass
            self._viewer_proc = None

    def _view_last(self) -> None:
        path = self.last_export
        if not path or not os.path.exists(path):
            messagebox.showinfo("No Export", "No exported file to view")
            return
        if not path.lower().endswith(".glb"):
            messagebox.showinfo("Unsupported", "Viewer only supports GLB files")
            return
        try:
            subprocess.Popen([sys.executable, "-m", "rigging_engine.viewer", path], shell=True)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch viewer: {e}")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = App()
    app.run()


if __name__ == "__main__":
    main()
