to get started, activate the virtual environment
```bash
source /opt/pytorch/bin/activate 
```
OR use alias:
```bash
activatevenv
```

the project is currently architected to that serve.py initializes the model into VRAM and an API where the /generate endpoint reloads the main.py module and calls the newest version of the function. to make changes to the output, modify main() in main.py

to run the server, do
```bash
python -m src.serve
```

currently, src/prompt_generator/prompt_gen_pipeline is the main interface for prompt generation portion of the codebase, and src/ has the rest.

715 > 198