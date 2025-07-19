import asyncio
import sys
from pathlib import Path
import importlib
import inspect
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Optional
import uvicorn

# Import model loading function
from src.util.get_model import get_model


# Initialize FastAPI app
app = FastAPI(title="NL2DiffTree Server", version="1.0.0")

# Add CORS middleware to handle cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model (loaded once on startup)
model = None
tokenizer = None
device = None


@app.on_event("startup")
async def startup_event():
    """Load the model when the server starts"""
    global model, tokenizer, device
    print("🚀 Starting FastAPI server...")
    print("📦 Loading model...")

    try:
        model, tokenizer, device = get_model()
        print("✅ Model loaded successfully!")
        print(f"🔧 Using device: {device}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        raise


def clear_main_module():
    """Clear the main module and related modules from sys.modules to force reload"""
    modules_to_clear = []

    # Find modules that should be reloaded
    for module_name in list(sys.modules.keys()):
        # Clear src.main and any modules that might depend on it
        if module_name in ["src.main", "main"]:
            modules_to_clear.append(module_name)
        # Also clear any modules that might have changed
        elif module_name.startswith("src.") and module_name not in [
            "src.init_model",  # Don't reload the model
            "src.util.get_model",  # Don't reload model utilities
        ]:
            # Only reload if it's not a critical system module
            if not any(
                critical in module_name for critical in ["init_model", "get_model"]
            ):
                modules_to_clear.append(module_name)

    # Clear the modules
    for module_name in modules_to_clear:
        if module_name in sys.modules:
            print(f"🔄 Reloading module: {module_name}")
            del sys.modules[module_name]


async def import_and_run_main(params: Optional[dict] = None):
    """Dynamically import and run the main function from src.main"""
    try:
        # Clear modules to ensure we get the latest version
        clear_main_module()

        # Dynamically import the main module
        import src.main as main_module

        # Check if main function exists and is callable
        if hasattr(main_module, "main") and callable(main_module.main):
            print("🚀 Executing main function...")

            # Try to call main function with parameters, fall back to no parameters
            main_func = main_module.main

            if params:
                try:
                    # First try calling with parameters
                    print(f"📥 Passing parameters to main function: {params}")
                    result = await main_func(params)  # type: ignore
                except TypeError as e:
                    # If it fails due to wrong number of arguments, try without parameters
                    if "positional argument" in str(e):
                        print(
                            "⚠️ Main function doesn't accept parameters, calling without them"
                        )
                        result = await main_func()  # type: ignore
                    else:
                        raise
            else:
                result = await main_func()  # type: ignore
            return result
        else:
            raise ValueError("No callable 'main' function found in src.main")

    except Exception as e:
        print(f"❌ Error importing or running main: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint with server info"""
    return {
        "message": "NL2DiffTree FastAPI Server",
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device) if device else None,
    }


@app.post("/generate")
@app.get("/generate")
async def generate(request: Optional[dict] = None):
    """
    Generate endpoint that executes the main function from src/main.py

    This endpoint dynamically imports and executes the main function,
    so changes to main.py are reflected without restarting the server.

    Supports both GET and POST requests for flexibility.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        print("🎯 Received generate request")

        if request:
            print(f"📝 Request parameters: {request}")

        # Execute the main function with hot reloading
        result = await import_and_run_main(request)

        return result

    except Exception as e:
        print(f"❌ Error during generation: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/reload")
async def reload_main():
    """
    Manually trigger a reload of the main module
    (though this happens automatically on each /generate call)
    """
    try:
        clear_main_module()
        return {"status": "success", "message": "Main module cleared from cache"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reload failed: {str(e)}")


if __name__ == "__main__":
    # Run the server
    print("🌐 Starting FastAPI server...")
    uvicorn.run(
        "src.serve:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # We handle our own reloading
        log_level="info",
    )
