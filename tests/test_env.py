"""Environment check. Run: python tests/test_env.py"""
import importlib
import sys

REQUIRED = ["torch", "torchvision", "cv2", "numpy", "pandas", "PIL", "skimage", "sklearn", "matplotlib",
            "albumentations", "fastapi", "uvicorn", "pydantic", "motor", "pymongo", "passlib", "jose", "reportlab", "tqdm"]


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    failed = []
    for n in REQUIRED:
        try:
            m = importlib.import_module(n)
            print(f"  OK   {n:15s} {getattr(m, '__version__', '')}")
        except Exception as e:
            print(f"  FAIL {n:15s} {e}"); failed.append(n)
    import torch
    print("CUDA available:", torch.cuda.is_available())
    print("PASSED" if not failed else f"Missing: {failed}")
    return 1 if failed else 0


def test_imports():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
