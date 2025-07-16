import os
import sys
import re
import asyncio
from pathlib import Path


class InteractiveRunner:
    def __init__(self, model, tokenizer, device, target_file_path):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.target_file_path = Path(target_file_path)
        self.module_name = self.target_file_path.stem
        self.current_task = None
        self.current_future = None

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

        # CRITICAL: Skip src.init_model to prevent model reloading
        if module_name == "src.init_model":
            return False

        # Skip src.util.get_model as it depends on init_model
        if module_name == "src.util.get_model":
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

    def _is_async_code(self, code):
        """Check if the code contains async main function or needs async execution"""
        # Look for async def main or asyncio.run patterns
        async_patterns = [
            r"async\s+def\s+main\s*\(",
            r"asyncio\.run\s*\(",
            r"await\s+",
        ]

        for pattern in async_patterns:
            if re.search(pattern, code):
                return True
        return False

    async def _run_async_code(self, code, namespace):
        """Execute code that contains async functions"""
        try:
            # Execute the code to define functions and variables
            exec(code, namespace)

            # If there's a main function, check if it's async and run it
            if "main" in namespace and callable(namespace["main"]):
                main_func = namespace["main"]
                if asyncio.iscoroutinefunction(main_func):
                    print("🚀 Running async main function...")
                    self.current_task = asyncio.create_task(main_func())
                    await self.current_task
                else:
                    print("🚀 Running sync main function...")
                    main_func()
            else:
                print("✅ Code executed successfully (no main function found)")

        except asyncio.CancelledError:
            print("🛑 Async execution was cancelled")
            raise
        except Exception as e:
            print(f"❌ Error running async code: {e}")
            import traceback

            traceback.print_exc()
        finally:
            self.current_task = None

    def _run_sync_code(self, code, namespace):
        """Execute synchronous code"""
        try:
            exec(code, namespace)

            # If there's a main function, run it
            if "main" in namespace and callable(namespace["main"]):
                print("🚀 Running main function...")
                namespace["main"]()
            else:
                print("✅ Code executed successfully (no main function found)")

        except Exception as e:
            print(f"❌ Error running sync code: {e}")
            import traceback

            traceback.print_exc()

    def cancel_current_execution(self):
        """Cancel the currently running async task or thread execution"""
        cancelled = False

        # Cancel async task if running
        if self.current_task and not self.current_task.done():
            print("🛑 Cancelling async task...")
            self.current_task.cancel()
            cancelled = True

        # Cancel thread future if running
        if self.current_future and not self.current_future.done():
            print("🛑 Cancelling thread execution...")
            self.current_future.cancel()
            cancelled = True

        if cancelled:
            print("🛑 Execution cancelled!")

        return cancelled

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

            # Check if code needs async execution
            if self._is_async_code(code):
                print("🔄 Detected async code, running with asyncio...")
                # Always run async code in a new thread to avoid event loop conflicts
                import concurrent.futures

                def run_async_in_new_loop():
                    return asyncio.run(self._run_async_code(code, namespace))

                with concurrent.futures.ThreadPoolExecutor() as executor:
                    self.current_future = executor.submit(run_async_in_new_loop)
                    try:
                        self.current_future.result()  # Wait for completion
                    except concurrent.futures.CancelledError:
                        print("🛑 Thread execution was cancelled")
                    except KeyboardInterrupt:
                        print("🛑 Execution interrupted")
                        if self.current_future and not self.current_future.done():
                            self.current_future.cancel()
                    finally:
                        self.current_future = None
            else:
                print("🔄 Running synchronous code...")
                try:
                    self._run_sync_code(code, namespace)
                except KeyboardInterrupt:
                    print("🛑 Execution interrupted")

        except KeyboardInterrupt:
            print("🛑 Execution interrupted")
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

    while True:
        try:
            print("=" * 50)
            print("👀 Press Enter to reload and run again, or Ctrl+C to exit...")
            input()  # Wait for Enter key
            print("🔄 Reloading and running...")
            print("=" * 50)
            runner.reload_and_run()
        except KeyboardInterrupt:
            print("\n👋 Exiting interactive runner...")
            break
        except EOFError:
            # Handle case where input stream is closed
            print("\n👋 Input stream closed, exiting...")
            break


if __name__ == "__main__":
    # Get target file from command line arguments or use default
    target_file = sys.argv[1] if len(sys.argv) > 1 else "main.py"
    start_interactive_runner(target_file)
