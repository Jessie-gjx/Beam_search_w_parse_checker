to get started, activate the virtual environment
```bash
source /opt/pytorch/bin/activate 
```
OR use alias:
```bash
activatevenv
```

the project is currently architected to that watcher.py initializes the model and loads into vram. then, whenever the enter key is pressed, main.py is called and run.

to run the watcher, do
```bash
python -m src.watcher
```

currently, src/prompt_generator/prompt_gen_pipeline is the main interface for prompt generation portion of the codebase, and src/ has the rest.

715 > 198