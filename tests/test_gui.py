import pytest


def test_gui_module_imports():
    from rigging_engine.gui import App
    assert App is not None


def test_gui_has_required_attributes():
    from rigging_engine.gui import App
    app = App.__new__(App)
    assert hasattr(app, "_export_char")
    assert hasattr(app, "_export_procedural")
    assert hasattr(app, "_export_weapon")
    assert hasattr(app, "_browse_rest")
    assert hasattr(app, "_browse_output")
    assert hasattr(app, "_view_last")
    assert hasattr(app, "_kill_viewer")


def test_main_can_import():
    import rigging_engine.main
    assert hasattr(rigging_engine.main, "main")


def test_main_has_gui_command():
    from rigging_engine.main import main
    import inspect
    src = inspect.getsource(main)
    assert "gui" in src
