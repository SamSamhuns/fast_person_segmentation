#!/bin/bash

usage() {
    echo "A server name and an HTTP port are necessary."
    echo "eg. \$ bash run_docker_server.sh -s server -h 8080"
    echo "Servers: server (aiortc), server_socketio (flask)"
    exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        -s|--server) server="$2"; shift ;;
        -h|--http) http="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

case $server in
    server|server_socketio) ;;
    *) usage ;;
esac
[ -n "$http" ] || usage

# each server has its own container name, so the two can run at the same time
cont_name="pseg_wcam_${server}_cont"

# Check if the container is running
if [ "$(docker ps -q -f name="^${cont_name}$")" ]; then
    # Stop the container
    echo "Stopping docker container '$cont_name'"
    docker stop "$cont_name"
    echo "Stopped container '$cont_name'"
fi

echo "Running docker with exposed http port: $http"
# HTTP_PORT: server_socketio writes this port in its web page
docker run --rm -d \
      --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 \
      --name "$cont_name" \
      -p 0.0.0.0:"$http":8080 \
      --env HTTP_PORT="$http" \
      pseg_wcam_server:latest \
      python3 "$server.py"
