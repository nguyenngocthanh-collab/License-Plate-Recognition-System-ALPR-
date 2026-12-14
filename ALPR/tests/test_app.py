import ast
from pathlib import Path


def test_application_imports_and_has_streamlit_entry_point():
    app_path = Path(__file__).parents[1] / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "src.services.recognition_service" in imports
    assert "streamlit" in {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "file_uploader" in source
    assert "recognize_detailed" in source


def test_app_uses_unified_service_pipeline_without_template_slicing():
    app_path = Path(__file__).parents[1] / "app.py"
    source = app_path.read_text(encoding="utf-8")
    assert "PlateTemplateOCR" not in source
    assert "segment_plate_characters" not in source
    assert "service.recognize_detailed(" in source
