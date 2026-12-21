"""Record the implementation used at evaluation time, including later fixes."""
import hashlib,json,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def record(out):
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for directory in ('step_agent','training') for p in (ROOT/directory).rglob('*.py')}
    import OCP
    result={'python':platform.python_version(),'ocp':getattr(OCP,'__version__','unknown'),'sha256':files,'scope':'Files on disk when evaluation starts; training snapshot is recorded separately'}
    (Path(out)/'implementation_sha256.json').write_text(json.dumps(result,indent=2));return result
