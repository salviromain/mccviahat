"""Physical node identity that survives CloudLab hostname changes across reboot."""
from pathlib import Path
import subprocess
import uuid


def hardware_uuid():
    path=Path('/sys/class/dmi/id/product_uuid')
    if not path.exists():
        return None
    try:
        value=path.read_text().strip()
    except OSError:
        try:
            value=subprocess.check_output(['sudo','-n','cat',str(path)],text=True,
                                          stderr=subprocess.DEVNULL,timeout=10).strip()
        except (OSError,subprocess.SubprocessError):
            return None
    try:
        parsed=uuid.UUID(value)
        if parsed.int in (0,(1<<128)-1):return None
        return str(parsed)
    except (ValueError,AttributeError):
        return None
