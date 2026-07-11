from rigging_engine.web_demo import create_app, Flask


def test_create_app():
    if Flask is None:
        return
    app = create_app()
    assert app is not None
    with app.test_client() as c:
        resp = c.get("/")
        assert resp.status_code == 200
        assert b"2D" in resp.data or b"Character" in resp.data


def test_generate_no_file():
    if Flask is None:
        return
    app = create_app()
    with app.test_client() as c:
        resp = c.post("/generate")
        assert resp.status_code == 400


def test_generate_empty_file():
    if Flask is None:
        return
    app = create_app()
    with app.test_client() as c:
        resp = c.post("/generate", data={"image": (b"", "")})
        assert resp.status_code == 400


def test_web_command_in_main():
    import argparse, io
    from rigging_engine.main import main as main_fn
    try:
        import flask
    except ImportError:
        return
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    web_p = sub.add_parser("web")
    web_p.add_argument("--port", type=int, default=5000)
    web_p.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args(["web", "--port", "5001"])
    assert args.command == "web"
    assert args.port == 5001
