
import importlib
import sys

print("Python:", sys.executable, flush=True)

for name in ["torch", "transformers", "peft", "bitsandbytes"]:
    print("Importing:", name, flush=True)
    module = importlib.import_module(name)
    print("OK:", name, getattr(module, "__version__", ""), flush=True)

print("All imports passed", flush=True)
