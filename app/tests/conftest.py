import asyncio
import inspect
import os

import pytest


# Establish the test database before any application module is imported.
# Individual API suites may still override get_db with their own isolated
# StaticPool engine, but the global application engine must never bind to a
# developer or production DATABASE_URL during collection.
os.environ["DATABASE_URL"] = "sqlite://"


def pytest_configure(config):
    config.addinivalue_line("markers", "asyncio: run async test functions with the built-in asyncio runner")


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if "asyncio" not in pyfuncitem.keywords:
        return None
    testfunction = pyfuncitem.obj
    if not inspect.iscoroutinefunction(testfunction):
        return None
    fixture_args = {
        name: pyfuncitem.funcargs[name]
        for name in pyfuncitem._fixtureinfo.argnames
    }
    asyncio.run(testfunction(**fixture_args))
    return True
