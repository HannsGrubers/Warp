"""Warp for Windows x64. Entry point for the native application launcher."""

import os
import sys
import time
import traceback

from studio_config import BASE, VERSION

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True


def launch():
    """Initialize OpenGL before Qt and choose normal startup or an isolated diagnostic run."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Warp.Windows.1")
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from ui import theme
    from viewport import configure_gl
    from window import Studio

    configure_gl()
    app = QApplication(sys.argv)
    app.setApplicationName("Warp")
    app.setApplicationVersion(VERSION)
    app.setOrganizationName("Warp")
    theme(app)
    diagnostic = "--check" in sys.argv[1:]
    window = Studio(diagnostic=diagnostic)
    if diagnostic:
        window.setAttribute(Qt.WA_DontShowOnScreen)
        window.resize(1440, 900)

    def exception(t, err, tb):
        text = "".join(traceback.format_exception(t, err, tb))
        print(text, file=sys.stderr, flush=True)
        if diagnostic:
            app.exit(1)
        else:
            window.report_error("Warp encountered an error", str(err), text)

    sys.excepthook = exception
    window.show()
    if diagnostic:
        from diagnostics import verify

        QTimer.singleShot(200, lambda: verify(app, window))
    else:
        QTimer.singleShot(100, lambda: window.start(sys.argv[1:]))
    return app.exec()


if __name__ == "__main__":
    if sys.stderr is None:
        folder = BASE / "Settings"
        folder.mkdir(exist_ok=True, parents=True)
        sys.stderr = (folder / "studio.log").open("a", encoding="utf-8", buffering=1)
        print("\n" + time.strftime("%Y-%m-%d %H:%M:%S") + f"   Warp {VERSION}", file=sys.stderr)
    if sys.stdout is None:
        sys.stdout = sys.stderr
    try:
        code = launch()
    except Exception:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        if "--check" not in sys.argv:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                0, "The application could not start.\n\n" + error[-1200:], "Warp", 0x10
            )
        code = 1
    sys.exit(code)
