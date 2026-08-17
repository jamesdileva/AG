from __future__ import annotations
import os
import subprocess
import sys
import threading
from tkinter import ttk, filedialog, messagebox, colorchooser
import tkinter as tk


# ── Dark theme helpers ─────────────────────────────────────────
BG = "#1b1d23"
PANEL = "#23262e"
ENTRY_BG = "#2c303a"
FG = "#d7dae0"
ACCENT = "#5b8def"
MUTED = "#8b90a0"


def _apply_dark_style(root: tk.Tk) -> None:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure(".", background=BG, foreground=FG,
                   font=("Segoe UI", 10))
    style.configure("TFrame", background=BG)
    style.configure("TLabelframe", background=BG, foreground=FG,
                    bordercolor="#3a3f4b", lightcolor=BG, darkcolor=BG)
    style.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                    font=("Segoe UI", 10, "bold"))
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("TButton", background=PANEL, foreground=FG,
                    bordercolor="#3a3f4b", lightcolor=PANEL, darkcolor=PANEL,
                    padding=4)
    style.map("TButton",
              background=[("active", "#333844"), ("pressed", ACCENT)],
              foreground=[("active", "#ffffff")])
    style.configure("TCheckbutton", background=BG, foreground=FG)
    style.configure("TRadiobutton", background=BG, foreground=FG)
    style.configure("TCombobox", background=ENTRY_BG, foreground=FG,
                    fieldbackground=ENTRY_BG, selectbackground=ACCENT,
                    arrowcolor=FG, bordercolor="#3a3f4b",
                    lightcolor=ENTRY_BG, darkcolor=ENTRY_BG)
    # Critical: readonly comboboxes draw their field using the "readonly" state's
    # fieldbackground/foreground. Without explicit mapping the OS-native element
    # falls back to system colors on focus-out, hiding the selected value.
    style.map("TCombobox",
              fieldbackground=[("readonly", ENTRY_BG), ("disabled", BG)],
              foreground=[("readonly", FG), ("disabled", MUTED)],
              background=[("readonly", ENTRY_BG), ("disabled", BG)],
              selectbackground=[("readonly", ACCENT)],
              selectforeground=[("readonly", "#ffffff")],
              arrowcolor=[("readonly", FG), ("disabled", MUTED)])
    style.configure("TNotebook", background=BG, bordercolor=BG)
    style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED,
                    padding=[10, 4])
    style.map("TNotebook.Tab",
              background=[("selected", ACCENT)],
              foreground=[("selected", "#ffffff")])
    style.configure("TSpinbox", background=ENTRY_BG, foreground=FG,
                    fieldbackground=ENTRY_BG)
    style.configure("Vertical.TScrollbar", background=PANEL, troughcolor=BG)


class App:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("AG Character & Weapon Studio")
        self.root.geometry("720x680")
        self.root.configure(bg=BG)
        _apply_dark_style(self.root)
        self._viewer_proc: subprocess.Popen | None = None
        self.last_export: str | None = None
        self._build_ui()

    # ── Layout ─────────────────────────────────────────────────
    def _build_ui(self) -> None:
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        char_frame = ttk.Frame(nb)
        proc_frame = ttk.Frame(nb)
        weapon_frame = ttk.Frame(nb)
        nb.add(char_frame, text=" Character (Photo) ")
        nb.add(proc_frame, text=" Procedural ")
        nb.add(weapon_frame, text=" Weapon / Object ")
        self._build_char_tab(char_frame)
        self._build_procedural_tab(proc_frame)
        self._build_weapon_tab(weapon_frame)

        # Bottom action bar
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Button(bar, text="View Last Export", command=self._view_last).pack(side="left", padx=4)
        ttk.Button(bar, text="Kill Viewer", command=self._kill_viewer).pack(side="left", padx=4)

        self.status_text = tk.Text(self.root, height=12, width=86,
                                    state="disabled", font=("Consolas", 9),
                                    bg="#15171c", fg="#c8e1c8",
                                    borderwidth=1)
        self.status_text.pack(fill="both", padx=8, pady=(0, 8), expand=True)

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

    @staticmethod
    def _section(parent: ttk.Frame, title: str) -> ttk.Frame:
        lf = ttk.LabelFrame(parent, text=title, padding=(10, 6))
        lf.pack(fill="x", padx=8, pady=6)
        return lf

    @staticmethod
    def _row(parent: tk.Widget, row: int, label: str | None,
             widget: tk.Widget, col: int = 0) -> None:
        if label:
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=3)
            widget.grid(row=row, column=1, sticky="ew", padx=8, pady=3)
        else:
            widget.grid(row=row, column=col, sticky="ew", padx=8, pady=3)

    # ── Character tab ──────────────────────────────────────────
    def _build_char_tab(self, parent: ttk.Frame) -> None:
        sec = self._section(parent, "Source")
        self.rest_path = tk.StringVar()
        ttk.Entry(sec, textvariable=self.rest_path, width=48,
                  ).grid(row=0, column=0, sticky="ew", padx=8, pady=3)
        ttk.Button(sec, text="Browse...", command=self._browse_rest).grid(row=0, column=1, padx=4, pady=3)
        sec.columnconfigure(0, weight=1)

        sec = self._section(parent, "Animation")
        r = 0
        ttk.Label(sec, text="Clip:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.clip_var = tk.StringVar(value="Static")
        ttk.Combobox(sec, textvariable=self.clip_var,
                     values=["Static", "idle", "walk", "run"], width=14, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        self.heat_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec, text="Heat Skinning", variable=self.heat_var
                        ).grid(row=r, column=2, sticky="w", padx=8, pady=3)

        sec = self._section(parent, "Output")
        self.out_path = tk.StringVar(value="poses/unity/character.zip")
        ttk.Entry(sec, textvariable=self.out_path, width=48,
                  
                  ).grid(row=0, column=0, sticky="ew", padx=8, pady=3)
        ttk.Button(sec, text="Browse...", command=self._browse_output).grid(row=0, column=1, padx=4, pady=3)
        sec.columnconfigure(0, weight=1)

        sec = self._section(parent, "SF3D Quality")
        r = 0
        ttk.Label(sec, text="Texture Res:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.char_tex_res = tk.IntVar(value=2048)
        ttk.Combobox(sec, textvariable=self.char_tex_res,
                     values=[512, 1024, 2048, 4096], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        r += 1
        ttk.Label(sec, text="Mesh Remesh:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.char_remesh = tk.StringVar(value="quad")
        ttk.Combobox(sec, textvariable=self.char_remesh,
                     values=["none", "triangle", "quad"], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="(quad = cleanest topology)").grid(row=r, column=2, sticky="w", padx=4, pady=3)
        r += 1
        ttk.Label(sec, text="Mesh Detail:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.char_vcount = tk.IntVar(value=50000)
        ttk.Combobox(sec, textvariable=self.char_vcount,
                     values=[20000, 50000, 100000, 200000], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="(higher = denser mesh)").grid(row=r, column=2, sticky="w", padx=4, pady=3)
        r += 1
        ttk.Label(sec, text="Lighting:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="Illumination estimation ON (PBR).").grid(row=r, column=1, sticky="w", padx=8, pady=3)

        self.char_btn = ttk.Button(parent, text="Generate Character", command=self._export_char,
                                    width=24)
        self.char_btn.pack(pady=10)

    # ── Procedural tab ─────────────────────────────────────────
    def _build_procedural_tab(self, parent: ttk.Frame) -> None:
        # Only the pipeline essentials live here: skeleton preset, mesh density,
        # species, gender, output + generate, and template save/load. Every
        # character-editor knob (clothing, hair, accessories, skin, eyes, nose,
        # jaw, belly, detail, eye glow, proportions, anatomy features) lives in
        # the viewer's live side panel, reached after Generate.
        # Pinned bottom action row (always visible).
        bottom = tk.Frame(parent, bg=BG)
        bottom.pack(fill="x", side="bottom", pady=(4, 8))

        sec = self._section(parent, "Body & Mesh")
        r = 0
        ttk.Label(sec, text="Skeleton Preset:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.proc_preset = tk.StringVar(value="default")
        ttk.Combobox(sec, textvariable=self.proc_preset,
                     values=["default", "tall", "short"], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        r += 1
        ttk.Label(sec, text="Subdivide:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.proc_subdivide = tk.IntVar(value=0)
        ttk.Spinbox(sec, from_=0, to=3, textvariable=self.proc_subdivide, width=6
                    ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="(mesh smoothness 0-3)").grid(row=r, column=2, sticky="w", padx=4, pady=3)

        sec = self._section(parent, "Character")
        r = 0
        ttk.Label(sec, text="Species:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.proc_species = tk.StringVar(value="human")
        ttk.Combobox(sec, textvariable=self.proc_species,
                      values=["human", "orc", "goblin", "elf"], width=10, state="readonly"
                      ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        r += 1
        ttk.Label(sec, text="Gender:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.proc_body_shape = tk.StringVar(value="androgynous")
        ttk.Combobox(sec, textvariable=self.proc_body_shape,
                      values=["androgynous", "masculine", "feminine"], width=11, state="readonly"
                      ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="(female/male)").grid(row=r, column=2, sticky="w", padx=4, pady=3)

        sec = self._section(parent, "Optional Texture Image")
        self.proc_image = tk.StringVar()
        ttk.Entry(sec, textvariable=self.proc_image, width=44,
                   ).grid(row=0, column=0, sticky="ew", padx=8, pady=3)
        ttk.Button(sec, text="Browse...", command=self._browse_proc_image).grid(row=0, column=1, padx=4, pady=3)
        ttk.Button(sec, text="Clear", command=self._clear_proc_image).grid(row=0, column=2, padx=4, pady=3)
        sec.columnconfigure(0, weight=1)

        sec = self._section(parent, "Export")
        self.proc_out = tk.StringVar(value="character.zip")
        ttk.Entry(sec, textvariable=self.proc_out, width=44,
                   ).grid(row=0, column=0, sticky="ew", padx=8, pady=3)
        ttk.Button(sec, text="Browse...", command=self._browse_proc_out).grid(row=0, column=1, padx=4, pady=3)
        sec.columnconfigure(0, weight=1)
        ttk.Label(sec, text="Edit live in the viewer: clothing, hair, skin, eyes, face, body, proportions.").grid(row=1, column=0, columnspan=2, sticky="w", padx=8, pady=3)

        self.proc_btn = ttk.Button(bottom, text="Generate Procedural Character", command=self._export_procedural,
                                    width=30)
        self.proc_btn.pack(side="left", padx=8)

        tmpl = tk.Frame(bottom, bg=BG)
        tmpl.pack(side="left", padx=6)
        ttk.Button(tmpl, text="Save Template", command=self._save_template).pack(side="left", padx=6)
        ttk.Button(tmpl, text="Load Template", command=self._load_template).pack(side="left", padx=6)

    # ── Weapon tab ─────────────────────────────────────────────
    def _build_weapon_tab(self, parent: ttk.Frame) -> None:
        sec = self._section(parent, "Source")
        self.weapon_image = tk.StringVar()
        ttk.Entry(sec, textvariable=self.weapon_image, width=48,
                  
                  ).grid(row=0, column=0, sticky="ew", padx=8, pady=3)
        ttk.Button(sec, text="Browse...", command=self._browse_weapon_img).grid(row=0, column=1, padx=4, pady=3)
        sec.columnconfigure(0, weight=1)

        sec = self._section(parent, "Output")
        self.weapon_out = tk.StringVar(value="weapon.zip")
        ttk.Entry(sec, textvariable=self.weapon_out, width=48,
                  
                  ).grid(row=0, column=0, sticky="ew", padx=8, pady=3)
        ttk.Button(sec, text="Browse...", command=self._browse_weapon_out).grid(row=0, column=1, padx=4, pady=3)
        sec.columnconfigure(0, weight=1)

        sec = self._section(parent, "Quality")
        r = 0
        ttk.Label(sec, text="Texture Res:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.wpn_tex_res = tk.IntVar(value=2048)
        ttk.Combobox(sec, textvariable=self.wpn_tex_res,
                     values=[512, 1024, 2048, 4096], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        r += 1
        ttk.Label(sec, text="Mesh Remesh:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.wpn_remesh = tk.StringVar(value="quad")
        ttk.Combobox(sec, textvariable=self.wpn_remesh,
                     values=["none", "triangle", "quad"], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="(quad = cleanest topology)").grid(row=r, column=2, sticky="w", padx=4, pady=3)
        r += 1
        ttk.Label(sec, text="Mesh Detail:").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.wpn_vcount = tk.IntVar(value=50000)
        ttk.Combobox(sec, textvariable=self.wpn_vcount,
                     values=[20000, 50000, 100000, 200000], width=12, state="readonly"
                     ).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(sec, text="(higher = denser mesh)").grid(row=r, column=2, sticky="w", padx=4, pady=3)

        self.wpn_btn = ttk.Button(parent, text="Generate Weapon", command=self._export_weapon,
                                  width=24)
        self.wpn_btn.pack(pady=10)

    # ── Shared helpers ─────────────────────────────────────────
    def _log(self, msg: str) -> None:
        self.status_text.config(state="normal")
        self.status_text.insert("end", msg + "\n")
        self.status_text.see("end")
        self.status_text.config(state="disabled")
        self.root.update()

    def _browse_rest(self) -> None:
        path = filedialog.askopenfilename(title="Select T-Pose Image",
                                          filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.rest_path.set(path)

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(title="Save As", defaultextension=".zip",
                                            filetypes=[("ZIP files", "*.zip"), ("GLB files", "*.glb"), ("OBJ files", "*.obj")])
        if path:
            self.out_path.set(path)

    def _browse_weapon_img(self) -> None:
        path = filedialog.askopenfilename(title="Select Weapon Image",
                                          filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.weapon_image.set(path)

    def _browse_weapon_out(self) -> None:
        path = filedialog.asksaveasfilename(title="Save Weapon As", defaultextension=".zip",
                                            filetypes=[("ZIP files", "*.zip"), ("OBJ files", "*.obj")])
        if path:
            self.weapon_out.set(path)

    def _browse_proc_image(self) -> None:
        path = filedialog.askopenfilename(title="Select Image for Vertex Colors",
                                          filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.proc_image.set(path)

    def _clear_proc_image(self) -> None:
        self.proc_image.set("")

    def _opt(self, attr: str, default: str) -> str:
        """Read a GUI var if present, else return a default. Editor knobs that
        were moved into the viewer panel no longer exist on the GUI, so any
        reference must degrade gracefully to a default."""
        v = getattr(self, attr, None)
        if v is not None:
            try:
                return v.get()
            except Exception:
                return default
        return default

    def _gather_procedural_dna(self) -> dict:
        from .species_presets import apply_species_bundle
        species = self.proc_species.get()
        # The GUI only sets the essentials (species + gender). All other
        # character-editor knobs are edited live in the viewer's side panel,
        # which seeds them from these defaults. Clothing defaults to a dressed
        # character so the viewer opens looking complete.
        dna = apply_species_bundle({
            "species": species,
            "body_shape": self.proc_body_shape.get(),
        }, species)
        dna.update({
            "hair": {"style": "short", "color": "black"},
            "clothing": {
                "shirt": {"color": "white"},
                "pants": {"color": "blue"},
                "shoes": {"color": "brown"},
            },
            "accessories": {},
            "body_type": "average",
            "belly": 1.0,
            "skin_detail": 0.5,
            "body_shape": self.proc_body_shape.get(),
            "girth": float(dna.get("girth", 1.0)),
        })
        return dna

    def _proc_features(self) -> dict:
        from .species_presets import apply_species_bundle
        species = self.proc_species.get()
        dna: dict = {"species": species}
        dna = apply_species_bundle(dna, species)
        return dna["features"]

    def _save_template(self) -> None:
        from .character_templates import save_template
        path = filedialog.asksaveasfilename(title="Save Character Template",
                                            defaultextension=".json",
                                            filetypes=[("JSON files", "*.json")])
        if not path:
            return
        try:
            save_template(os.path.basename(path).rsplit(".", 1)[0],
                          self._gather_procedural_dna(), directory=os.path.dirname(path))
            self._log(f"Template saved: {path}")
        except Exception as e:
            self._log(f"Template save error: {e}")

    def _load_template(self) -> None:
        from .character_templates import load_template
        path = filedialog.askopenfilename(title="Load Character Template",
                                          filetypes=[("JSON files", "*.json")])
        if not path:
            return
        try:
            dna = load_template(path)
            # Only the GUI-level essentials are reflected here; the rest of the
            # editor knobs are applied when the viewer opens this template.
            if dna.get("species"):
                self.proc_species.set(dna["species"])
            body_shape = dna.get("body_shape")
            if not body_shape:
                body_shape = (dna.get("face") or {}).get("body_shape")
            if body_shape:
                self.proc_body_shape.set(body_shape)
            self._log(f"Template loaded: {path}")
        except Exception as e:
            self._log(f"Template load error: {e}")

    def _browse_proc_out(self) -> None:
        path = filedialog.asksaveasfilename(title="Save Procedural Character As", defaultextension=".zip",
                                            filetypes=[("ZIP files", "*.zip"), ("OBJ files", "*.obj")])
        if path:
            self.proc_out.set(path)

    # ── Export: Procedural ────────────────────────────────────
    def _export_procedural(self) -> None:
        self.proc_btn.config(state="disabled")
        self._log("Starting procedural character generation...")
        threading.Thread(target=self._run_export_procedural, daemon=True).start()

    def _run_export_procedural(self) -> None:
        try:
            from .character_mesh import generate_character
            out_path = self.proc_out.get()
            img_path = self.proc_image.get() or None
            try:
                subdivide = int(self.proc_subdivide.get())
            except (tk.TclError, ValueError):
                subdivide = 0
            # GUI sets only the essentials; the viewer panel owns the rest.
            character_dna = self._gather_procedural_dna()
            # If the user previously saved their live in-viewer edits (Save in
            # the viewer writes a <output>.dna.json sidecar), reuse that so the
            # export reflects the edits instead of the GUI defaults.
            sidecar = os.path.splitext(out_path)[0] + ".dna.json"
            if os.path.exists(sidecar):
                try:
                    import json as _json
                    with open(sidecar, encoding="utf-8") as f:
                        saved = _json.load(f)
                    if isinstance(saved, dict):
                        character_dna.update(saved)
                        character_dna["body_shape"] = saved.get(
                            "body_shape", character_dna.get("body_shape"))
                        self._log(f"  Loaded viewer edits from sidecar: {sidecar}")
                except Exception as e:
                    self._log(f"  Sidecar load skipped: {e}")
            result = generate_character(
                image_path=img_path,
                output_path=out_path,
                mode="procedural",
                skeleton_preset=self.proc_preset.get(),
                subdivide=subdivide,
                character_dna=character_dna,
            )
            self._log(f"  Exported: {result['output_path']}")
            self._log(f"  Verts: {result['num_verts']}  Tris: {result['num_tris']}  Skeleton: {result['skeleton_preset']}  Bones: {result['skeleton_bones']}")

            exported = result.get("exported", [result.get("output_path", "")])
            self.last_export = result.get("output_path", out_path)
            skel_arg = f"--skeleton={self.proc_preset.get()}"
            for p in exported:
                if p and p.lower().endswith((".zip", ".glb", ".obj")):
                    self._launch_preview(p, extra_args=[skel_arg], character_dna=character_dna)
                    break
        except Exception as e:
            self._log(f"ERROR: {e}")
            import traceback
            self._log(traceback.format_exc())
            messagebox.showerror("Procedural Generation Failed", str(e))
        finally:
            self.root.after(0, lambda: self.proc_btn.config(state="normal"))

    # ── Export: Character ──────────────────────────────────────
    def _export_char(self) -> None:
        rest = self.rest_path.get()
        if not rest or not os.path.exists(rest):
            messagebox.showerror("Error", "Please select a valid source image")
            return
        self.char_btn.config(state="disabled")
        self._log("Starting character export...")
        threading.Thread(target=self._run_export_char, daemon=True).start()

    def _run_export_char(self) -> None:
        try:
            from .character_mesh import generate_character
            out_path = self.out_path.get()
            if not out_path.lower().endswith((".zip", ".obj")):
                out_path = out_path.rsplit(".", 1)[0] + ".zip"
            result = generate_character(
                image_path=self.rest_path.get(),
                output_path=out_path,
                mode="sf3d",
                texture_resolution=self.char_tex_res.get(),
                remesh=self.char_remesh.get(),
                vertex_count=self.char_vcount.get(),
            )
            self._log(f"  Exported: {result['output_path']}")
            self._log(f"  Verts: {result['num_verts']}  Tris: {result['num_tris']}  Backend: {result['backend_used']}  Mode: SF3D")

            exported = result.get("exported", [result.get("output_path", "")])
            self.last_export = result.get("output_path", out_path)
            # SF3D is its own pipeline: show the real exported mesh as a plain
            # preview (no character-creator panel, no procedural rebuild).
            for p in exported:
                if p and p.lower().endswith((".zip", ".glb", ".obj")):
                    self._launch_preview(p)
                    break
        except Exception as e:
            self._log(f"ERROR: {e}")
            import traceback
            self._log(traceback.format_exc())
            messagebox.showerror("Export Failed", str(e))
        finally:
            self.root.after(0, lambda: self.char_btn.config(state="normal"))

    # ── Export: Weapon ─────────────────────────────────────────
    def _export_weapon(self) -> None:
        img = self.weapon_image.get()
        if not img or not os.path.exists(img):
            messagebox.showerror("Error", "Please select a valid weapon image")
            return
        self.wpn_btn.config(state="disabled")
        self._log("Starting weapon generation...")
        threading.Thread(target=self._run_export_weapon, daemon=True).start()

    def _run_export_weapon(self) -> None:
        try:
            from .weapon_mesh import generate_weapon
            result = generate_weapon(
                image_path=self.weapon_image.get(),
                output_path=self.weapon_out.get(),
                remesh=self.wpn_remesh.get(),
                vertex_count=self.wpn_vcount.get(),
                texture_resolution=self.wpn_tex_res.get(),
            )
            self._log(f"  Exported: {result['output_path']}")
            self._log(f"  Verts: {result['num_verts']}  Tris: {result['num_tris']}  Backend: {result['backend_used']}")
            exported = result.get("exported", [result.get("output_path", "")])
            for p in exported:
                if p and p.lower().endswith((".zip", ".glb", ".obj")):
                    self.last_export = p
                    self._launch_preview(p)
                    break
        except Exception as e:
            self._log(f"ERROR: {e}")
            import traceback
            self._log(traceback.format_exc())
            messagebox.showerror("Weapon Generation Failed", str(e))
        finally:
            self.root.after(0, lambda: self.wpn_btn.config(state="normal"))

    # ── Viewer ─────────────────────────────────────────────────
    def _launch_preview(self, path: str, extra_args: list[str] | None = None,
                         character_dna: dict | None = None) -> None:
        self._kill_viewer()
        try:
            extra_args = list(extra_args or [])
            # The character-creator side panel (--edit) is only for the Procedural
            # tab, which passes a creator flag (--skeleton / --image). SF3D and
            # weapon exports show the real mesh as a plain preview.
            is_creator = any(
                a.startswith("--skeleton") or a.startswith("--image") for a in extra_args
            )
            cmd = [sys.executable, "-m", "rigging_engine.viewer", path, "--reload"]
            if is_creator:
                cmd.append("--edit")
            cmd.extend(extra_args)
            if character_dna is not None:
                import json as _json
                cmd.append("--dna=" + _json.dumps(character_dna))
            self._viewer_proc = subprocess.Popen(cmd)
            self._log("  Viewer launched" + (" (character creator mode)" if is_creator else ""))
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
        if not path.lower().endswith((".zip", ".glb", ".obj")):
            messagebox.showinfo("Unsupported", "Viewer only supports ZIP, GLB, and OBJ files")
            return
        try:
            subprocess.Popen([sys.executable, "-m", "rigging_engine.viewer", path])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch viewer: {e}")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = App()
    app.run()


if __name__ == "__main__":
    main()
