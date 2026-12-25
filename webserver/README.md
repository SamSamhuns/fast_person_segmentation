# Person Segmentation Web Servers

[![Python 3.11](https://img.shields.io/badge/python-3.11-green.svg)](https://www.python.org/downloads/release/python-3110/)

- [Person Segmentation Web Servers](#person-segmentation-web-servers)
  - [Using Docker](#using-docker)
  - [Local setup](#local-setup)

| Server                | Function                                                 |
| --------------------- | -------------------------------------------------------- |
| `server.py`           | aiortc, peer-to-peer video from the browser camera       |
| `server_socketio.py`  | flask with socketio, frames from the browser camera      |
| `server_cv2_local.py` | flask, reads the camera of the computer that runs it     |

All servers use the same `cv_client/`, `requirements.txt` and `Dockerfile`.

## Using Docker

NOTE: There might be building issues with docker for MacOS with the M-series arm chips. Use local setup as an alternative.

```bash
docker build -t pseg_wcam_server:latest .
bash run_docker_server.sh -s server -h 8080           # aiortc
bash run_docker_server.sh -s server_socketio -h 8000  # flask with socketio
# go to http://localhost:8080/ or http://localhost:8000/ in your browser
```

The containers run in the background. To stop one, use `docker stop pseg_wcam_server_cont` or `docker stop pseg_wcam_server_socketio_cont`.

`server_cv2_local.py` reads the camera of the computer, so run it with the local setup.

## Local setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python server.py  # or server_socketio.py or server_cv2_local.py
# go to http://localhost:8080/ in your browser
```
