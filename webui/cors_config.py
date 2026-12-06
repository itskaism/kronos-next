def configure_cors(app, origins):
    """Enable CORS only when explicit origins are configured."""
    if not origins:
        return False

    try:
        from flask_cors import CORS
    except ImportError as exc:
        raise RuntimeError(
            "KRONOS_CORS_ORIGINS requires flask-cors. Install webui/requirements.txt or unset KRONOS_CORS_ORIGINS."
        ) from exc

    CORS(app, origins=origins)
    return True
