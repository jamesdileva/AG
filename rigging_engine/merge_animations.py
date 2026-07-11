"""Merge multiple animated GLTF/GLB files into one GLB with all animation tracks."""
import json, sys, copy, base64, struct

def _load_gltf_or_glb(path: str) -> tuple[dict, bytes]:
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(0)
    if head == b"glTF":
        from .gltf_exporter import load_glb
        return load_glb(path)
    f.seek(0)
    data = json.loads(f.read().decode("utf-8"))
    buf = data["buffers"][0]
    uri = buf.get("uri", "")
    if uri.startswith("data:application/octet-stream;base64,"):
        bin_data = base64.b64decode(uri.split(",")[1])
    elif uri:
        import os
        base = os.path.dirname(os.path.abspath(path))
        bin_path = os.path.join(base, uri)
        with open(bin_path, "rb") as bf:
            bin_data = bf.read()
    else:
        raise ValueError(f"No buffer URI in GLTF: {path}")
    return data, bin_data

def merge_gltf_animations(gltf_paths: list[str], output_path: str, names: list[str] | None = None):
    from .gltf_exporter import write_glb
    merged = None
    combined_buffer = b""

    for idx, path in enumerate(gltf_paths):
        data, buf_data = _load_gltf_or_glb(path)

        if merged is None:
            merged = copy.deepcopy(data)
            first_anim = merged.get("animations", [None])[0]
            merged["animations"] = [first_anim] if first_anim else []
            combined_buffer = buf_data

            merged_bvs = merged.get("bufferViews", [])
            for acc in merged.get("accessors", []):
                bv_idx = acc.get("bufferView", 0)
                if bv_idx < len(merged_bvs):
                    acc["byteOffset"] = merged_bvs[bv_idx]["byteOffset"] + acc.get("byteOffset", 0)
                    acc["bufferView"] = 0
            continue

        base_buffer_len = len(combined_buffer)
        combined_buffer += buf_data

        anim = copy.deepcopy(data["animations"][0])
        if names and idx - 1 < len(names):
            anim["name"] = names[idx - 1]

        bvs = data.get("bufferViews", [])
        samp_in = anim["samplers"][0]["input"]
        time_acc = copy.deepcopy(data["accessors"][samp_in])
        bv_idx = time_acc.get("bufferView", 0)
        bv_off = bvs[bv_idx]["byteOffset"] if bv_idx < len(bvs) else 0
        time_acc["byteOffset"] = bv_off + time_acc.get("byteOffset", 0) + base_buffer_len
        time_acc["bufferView"] = 0
        merged["accessors"].append(time_acc)
        new_time_idx = len(merged["accessors"]) - 1

        for samp in anim["samplers"]:
            old_out = samp["output"]
            old_bone_acc = data["accessors"][old_out]
            bv_idx = old_bone_acc.get("bufferView", 0)
            bv_off = bvs[bv_idx]["byteOffset"] if bv_idx < len(bvs) else 0
            new_bone_offset = bv_off + old_bone_acc.get("byteOffset", 0) + base_buffer_len
            new_bone_acc = copy.deepcopy(old_bone_acc)
            new_bone_acc["byteOffset"] = new_bone_offset
            new_bone_acc["bufferView"] = 0
            merged["accessors"].append(new_bone_acc)
            samp["output"] = len(merged["accessors"]) - 1
            samp["input"] = new_time_idx

        merged["animations"].append(anim)

    merged["bufferViews"] = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(combined_buffer)},
    ]

    if output_path.lower().endswith(".gltf"):
        output_path = output_path.rsplit(".", 1)[0] + ".glb"
    write_glb(merged, combined_buffer, output_path)
    print(f"Merged {len(gltf_paths)} animations into {output_path}")
    print(f"Tracks: {', '.join(a['name'] for a in merged['animations'])}")
    return output_path

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m rigging_engine.merge_animations out.glb in1.glb in2.glb ...")
        sys.exit(1)
    output = sys.argv[1]
    inputs = sys.argv[2:]
    merge_gltf_animations(inputs, output)
