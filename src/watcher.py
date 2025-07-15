import os
import sys
import re
from pathlib import Path


class InteractiveRunner:
    def __init__(self, model, tokenizer, device, target_file_path):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.target_file_path = Path(target_file_path)
        self.module_name = self.target_file_path.stem

    def clear_imported_modules(self, code):
        """Clear imported modules from sys.modules to force reload"""
        # Find all project modules currently loaded
        modules_to_clear = set()

        # Get all modules that look like project modules
        for module_name in list(sys.modules.keys()):
            if self._should_reload_module(module_name):
                modules_to_clear.add(module_name)

        # Clear the modules from sys.modules
        for module_name in modules_to_clear:
            if module_name in sys.modules:
                print(f"🔄 Reloading module: {module_name}")
                del sys.modules[module_name]

    def _should_reload_module(self, module_name):
        """Determine if a module should be reloaded"""
        # Skip standard library modules
        standard_library_modules = {
            "asyncio",
            "os",
            "sys",
            "re",
            "pathlib",
            "json",
            "time",
            "datetime",
            "collections",
            "itertools",
            "functools",
            "operator",
            "typing",
            "logging",
            "traceback",
            "importlib",
            "threading",
            "multiprocessing",
            "subprocess",
            "shutil",
            "tempfile",
            "urllib",
            "http",
            "socket",
            "ssl",
            "hashlib",
            "base64",
            "uuid",
            "pickle",
            "csv",
            "xml",
            "html",
        }

        # Skip common third-party packages
        common_third_party = {
            "numpy",
            "pandas",
            "torch",
            "tensorflow",
            "sklearn",
            "matplotlib",
            "requests",
            "flask",
            "django",
            "fastapi",
            "pytest",
            "click",
            "transformers",
            "datasets",
            "huggingface_hub",
            "tokenizers",
        }

        # Get the top-level module name
        top_level = module_name.split(".")[0]

        # Skip if it's a standard library or common third-party module
        if top_level in standard_library_modules or top_level in common_third_party:
            return False

        # Skip built-in modules and private modules
        if module_name.startswith("_") or module_name.startswith("__"):
            return False

        # Reload if it's clearly a project module
        if module_name.startswith("src."):
            return True

        # Reload if it's a local module (no dots means it's in current directory)
        if "." not in module_name and module_name in ["main", "test", "app", "config"]:
            return True

        # Check if the module has a file path in the current project directory
        if module_name in sys.modules:
            module = sys.modules[module_name]
            if hasattr(module, "__file__") and module.__file__:
                module_path = Path(module.__file__).resolve()
                project_path = Path(__file__).parent.resolve()
                try:
                    module_path.relative_to(project_path)
                    return True  # Module is within project directory
                except ValueError:
                    pass  # Module is outside project directory

        return False

    def reload_and_run(self):
        try:
            with open(self.target_file_path, "r") as f:
                code = f.read()

            # Clear imported modules to force reload
            self.clear_imported_modules(code)

            namespace = {
                "model": self.model,
                "tokenizer": self.tokenizer,
                "device": self.device,
                "__name__": "__main__",
            }

            exec(code, namespace)

        except Exception as e:
            print(f"❌ Error running {self.target_file_path.name}: {e}")
            import traceback

            traceback.print_exc()


def start_interactive_runner(target_file="test_model.py"):
    """
    Start an interactive runner that reruns the target file when Enter is pressed.

    Args:
        target_file: The file to run (default: "test_model.py")
    """
    print("🚀 Loading model and tokenizer...")

    from src.init_model import model, tokenizer, device

    print(f"✅ Model loaded on {device}")

    current_dir = Path(__file__).parent
    target_file_path = current_dir / target_file

    if not target_file_path.exists():
        print(f"❌ Target file {target_file_path} does not exist!")
        return

    print(f"🎯 Interactive runner for {target_file_path.name}")
    print("Press Enter to run/reload, or Ctrl+C to exit")
    print("=" * 50)

    runner = InteractiveRunner(model, tokenizer, device, target_file_path)

    # Run once initially
    runner.reload_and_run()

    try:
        while True:
            print("=" * 50)
            print("👀 Press Enter to reload and run again, or Ctrl+C to exit...")
            input()  # Wait for Enter key
            print("🔄 Reloading and running...")
            print("=" * 50)
            runner.reload_and_run()
    except KeyboardInterrupt:
        print("\n👋 Exiting interactive runner...")


if __name__ == "__main__":
    target_file = sys.argv[1] if len(sys.argv) > 1 else "main.py"
    start_interactive_runner(target_file)
