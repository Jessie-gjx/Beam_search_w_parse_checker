source /opt/pytorch/bin/activate OR use alias activatevenv

gunicorn src.serve:app   -k uvicorn.workers.UvicornWorker   --workers 4   --preload