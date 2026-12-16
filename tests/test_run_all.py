from importlib.util import find_spec

from src.run_all import STEPS, command


def test_every_step_has_an_existing_script():
    for step in STEPS:
        for quick in (True, False):
            assert find_spec(command(step, quick, batch=8, workers=2)[0])
