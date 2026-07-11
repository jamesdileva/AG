from __future__ import annotations
import base64
import io
import os
import tempfile
from pathlib import Path

try:
    from flask import Flask, render_template_string, request, send_file
except ImportError:
    Flask = None


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
  <title>2D → 3D Character Generator</title>
  <style>
    body { font-family: sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; }
    h1 { color: #333; }
    form { background: #f5f5f5; padding: 20px; border-radius: 8px; }
    label { display: block; margin: 10px 0 4px; font-weight: bold; }
    select, input[type=file], input[type=text] { width: 100%; padding: 8px; margin-bottom: 12px; }
    input[type=submit] { background: #4a90d9; color: white; border: none; padding: 12px 24px; border-radius: 4px; cursor: pointer; font-size: 16px; }
    input[type=submit]:hover { background: #357abd; }
    .note { color: #666; font-size: 0.9em; margin-bottom: 20px; }
  </style>
</head>
<body>
  <h1>2D → 3D Character Generator</h1>
  <p class="note">Upload a T-pose character image to generate a 3D animated GLB model.</p>
  <form method="post" enctype="multipart/form-data" action="/generate">
    <label>Character Image (T-Pose, PNG/JPG):</label>
    <input type="file" name="image" accept="image/png,image/jpeg" required>

    <label>Animation:</label>
    <select name="clip">
      <option value="idle">Idle</option>
      <option value="walk">Walk</option>
      <option value="run">Run</option>
    </select>

    <label>Output Format:</label>
    <select name="format">
      <option value="glb">GLB</option>
      <option value="fbx">FBX</option>
    </select>

    <label>Build Mesh:</label>
    <select name="mesh">
      <option value="1">Yes (with stick figure body)</option>
      <option value="0">No (skeleton only)</option>
    </select>

    <input type="submit" value="Generate 3D Character">
  </form>
</body>
</html>"""


def create_app() -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template_string(HTML_PAGE)

    @app.route("/generate", methods=["POST"])
    def generate():
        if "image" not in request.files:
            return "No image uploaded", 400
        file = request.files["image"]
        if file.filename == "":
            return "No file selected", 400

        clip = request.form.get("clip", "idle")
        fmt = request.form.get("format", "glb")
        build_mesh = request.form.get("mesh", "1") == "1"

        suffix = ".fbx" if fmt == "fbx" else ".glb"
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
            file.save(tmp_img.name)
            img_path = tmp_img.name
        out_path = tempfile.mktemp(suffix=suffix)

        try:
            from .main import run_animation_pipeline
            result = run_animation_pipeline(
                rest_path=img_path,
                output=out_path,
                build_mesh=build_mesh,
                fmt=fmt,
                builtin_clip=clip,
                animation_name=clip.capitalize(),
            )
            output_path = result.get("output_path", out_path)
            return send_file(output_path, as_attachment=True, download_name=f"character{suffix}")
        except Exception as e:
            return f"Error: {e}", 500
        finally:
            try:
                os.unlink(img_path)
            except Exception:
                pass

    return app


def main() -> None:
    if Flask is None:
        print("Flask is required: pip install flask")
        return
    app = create_app()
    print("Web demo running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)


if __name__ == "__main__":
    main()
