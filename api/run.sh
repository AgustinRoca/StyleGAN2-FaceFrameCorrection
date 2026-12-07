#!/bin/bash
# Runs the API from this folder, with the virtualenv's gunicorn if there is one
cd "$(dirname "$0")" || exit 1
if [ -x venv/bin/gunicorn ]; then
    GUNICORN=venv/bin/gunicorn
elif [ -x ~/venv/bin/gunicorn ]; then
    GUNICORN=~/venv/bin/gunicorn
else
    GUNICORN=gunicorn
fi
exec "$GUNICORN" --bind 0.0.0.0:5000 --workers 2 --timeout 4800 face_generator:app
