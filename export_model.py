"""Export a small merged CorpocrusherAI model to Transformers.js ONNX q8."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Training run directory containing merged/ and manifest.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--include-fp32", action="store_true")
    args = p.parse_args()
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    run = args.run.resolve()
    output = args.output.resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    model = run / "merged"
    if not (model / "config.json").is_file():
        raise ValueError("Train and merge the model before exporting")
    if manifest["base_model"].endswith("1.7B-Instruct"):
        raise ValueError("Use tiny or browser profile for this exporter. Desktop is intended for Python inference.")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    optimum = shutil.which("optimum-cli")
    if not optimum:
        raise RuntimeError("Install requirements-export.txt first")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Build in a staging directory and publish locally only after successful checks.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "exported"
        subprocess.run([optimum, "export", "onnx", "--model", str(model),
                        "--task", "text-generation-with-past", "--opset", "17",
                        str(stage)], check=True)
        src = stage / "model.onnx"
        if not src.exists():
            raise RuntimeError("The exporter did not produce a single cached decoder model.onnx")
        bundle = Path(tmp) / "bundle"
        dest = bundle / "onnx"
        dest.mkdir(parents=True)
        target = dest / "model_quantized.onnx"
        quantize_dynamic(str(src), str(target), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"])
        onnx.checker.check_model(str(target))
        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        names = [i.name for i in session.get_inputs()]
        if "input_ids" not in names or not any("past_key_values" in n for n in names):
            raise RuntimeError(f"Unexpected cached decoder inputs: {names}")
        if not any(o.name == "logits" for o in session.get_outputs()):
            raise RuntimeError("No logits output")
        if args.include_fp32:
            # Small profiles export without external data under normal conditions.
            # Copy any external data files beside model.onnx if Optimum emits them.
            shutil.copy2(src, dest / src.name)
            graph = onnx.load(str(src), load_external_data=False)
            for tensor in graph.graph.initializer:
                for item in tensor.external_data:
                    if item.key == "location":
                        file = (stage / item.value).resolve()
                        if not file.is_relative_to(stage.resolve()):
                            raise ValueError("Unsafe external data path")
                        target_file = dest / item.value
                        target_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file, target_file)
        for path in model.iterdir():
            if path.is_file() and (path.suffix in (".json", ".txt", ".jinja", ".model") or path.name.startswith("tokenizer.")):
                if not path.name.endswith(".safetensors.index.json"):
                    shutil.copy2(path, bundle / path.name)
        shutil.copy2(run / "manifest.json", bundle / "training_manifest.json")
        sources_file = run / "document_sources.jsonl"
        if sources_file.is_file():
            shutil.copy2(sources_file, bundle / sources_file.name)
        task_sources = run / "reviewed_task_sources.json"
        if task_sources.is_file():
            shutil.copy2(task_sources, bundle / task_sources.name)
        # Do not imply the raw document sources have the same terms as the base.
        # Even chat datasets can have separate attribution/redistribution requirements.
        licenses = {d.get("declared_license") for d in manifest.get("datasets", [])}
        needs_review = bool(manifest.get("publication_review_required") or licenses - {"apache-2.0"})
        license_field = "other" if needs_review else "apache-2.0"
        (bundle / "README.md").write_text(
            "---\nlicense: " + license_field + "\nbase_model: " + manifest["base_model"] +
            "\npipeline_tag: text-generation\ntags:\n- onnx\n- transformers.js\n---\n"
            "# CorpocrusherAI\n\nLocal LoRA fine-tune of " + manifest["base_model"] +
            " (see training_manifest.json for base revision and datasets). "
            "The SmolLM2 base is Apache 2.0; the generated license metadata is not a legal determination. "
            "Review all dataset rights and attribution before publishing. "
            "For raw Hub documents, document_sources.jsonl records the sampled source metadata. "
            "Do not assume a trained model is free of source material or private data.\n\n"
            "Quantized cached decoder export. CPU ONNX loading was checked; "
            "browser compatibility, accuracy, and safety require separate testing. "
            "This small experimental model can hallucinate and is not a reliable source of facts.\n",
            encoding="utf-8")
        del session
        shutil.move(str(bundle), str(output))
    print(f"Export complete: {output}\nTest in the site's model library after uploading, before using it.")


if __name__ == "__main__":
    main()
