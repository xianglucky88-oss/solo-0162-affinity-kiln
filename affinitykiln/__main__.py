"""Emit one JSON record for each demonstrated recommendation workflow."""
import json
import sys
from .workflows import run

def main(argv):
    if argv and argv[0] in {"calibration", "display-calibration", "display_calibration", "displaycal"}:
        from .displaycal.cli import main as calibration_main
        return calibration_main(argv[1:])
    if len(argv) > 1:
        raise SystemExit('usage: python3 -m affinitykiln [workflow name]')
    if not argv:
        for name, result in run():
            print(json.dumps({'workflow': name, 'result': result}))
        return
    for name, result in run():
        if name == argv[0]:
            print(json.dumps({'workflow': name, 'result': result}))
            return
    raise SystemExit(f'unknown workflow: {argv[0]}')

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
