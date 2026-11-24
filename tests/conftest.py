import pytest


@pytest.fixture(scope='session')
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.shutdown()
