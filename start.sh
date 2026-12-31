#!/usr/bin/env bash
# Starts the services named, in one of two modes:
#   ./start.sh SERVICE ...                        the whole GPU
#   ./start.sh --mig SERVICE [PROFILE] ...        MIG instances
#   ./start.sh server sync_agent dashboard asr_service llm_extraction_service video_service
#   ./start.sh --mig server asr_service 1g video_service 1g llm_extraction_service 2g
# Without --mig, MIG is turned off and every GPU service named runs on the whole GPU.
# With --mig, MIG is turned on (a 2g and a 1g instance) and each GPU service (asr_service,
# llm_extraction_service, video_service) runs on the instance whose profile follows its name.
# server, sync_agent and dashboard never take a device. Only the services named are started.
# Switching modes stops the GPU services first: MIG can't change while they hold the GPU.
# With --mig, run it again after a reboot: the instances, and so their UUIDs, are made anew.
set -euo pipefail

hotspot() {
    nmcli device wifi hotspot ifname wlP1p1s0 ssid ThorHotspot password YourPassword123
}


usage() {
    echo "usage: $0 SERVICE ..." >&2
    echo "       $0 --mig SERVICE [PROFILE] ..." >&2
    echo "  GPU services (a PROFILE, 1g or 2g, after each with --mig):" >&2
    echo "    asr_service | llm_extraction_service | video_service" >&2
    echo "  others: server | sync_agent | dashboard" >&2
    exit 1
}

mig_enabled() {
    [ "$(nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader)" = "Enabled" ]
}

stop_gpu_services() {
    docker compose stop asr_service llm_extraction_service video_service
}

# Turns MIG mode on and makes a 2g and a 1g instance.
enable_mig() {
    # Turning MIG mode on needs the GPU free of the desktop, so only do it when it's still off.
    if ! mig_enabled; then
        stop_gpu_services
        systemctl isolate multi-user.target
        nvidia-smi -pm 1
        nvidia-smi -mig 1
    fi

    # Only when there are none yet, so running the script again doesn't add more.
    if ! nvidia-smi -L | grep -q 'MIG '; then
        nvidia-smi mig -cgi 83 -C   # 2g
        nvidia-smi mig -cgi 78 -C   # 1g
        #systemctl start gdm3
    fi
}

# Undoes enable_mig: removes the MIG instances, turns MIG mode off and brings back the boot target
# (the desktop, if it boots into one).
disable_mig() {
    mig_enabled || return 0
    stop_gpu_services
    # Compute instances go before the GPU instances they live in.
    if nvidia-smi -L | grep -q 'MIG '; then
        nvidia-smi mig -dci
        nvidia-smi mig -dgi
    fi
    nvidia-smi -mig 0
    systemctl isolate default.target
}

# The UUID of the MIG instance of a profile (1g, 2g).
mig_uuid() {
    local uuid
    uuid=$(nvidia-smi -L | grep -oP "MIG ${1}\.\S+.*UUID: \KMIG-[0-9a-f-]+" | head -n1) || true
    [ -n "$uuid" ] || { echo "no MIG $1 instance" >&2; exit 1; }
    echo "$uuid"
}


# --mig can go anywhere among the arguments.
mig=0
args=()
for arg in "$@"; do
    if [ "$arg" = --mig ]; then mig=1; else args+=("$arg"); fi
done
set -- "${args[@]}"
(( $# > 0 )) || usage

# Check the arguments before switching modes, so a typo doesn't stop services or touch MIG.
i=1
while (( i <= $# )); do
    service=${!i}
    case $service in
        server|sync_agent|dashboard) ;;
        asr_service|llm_extraction_service|video_service)
            if (( mig == 1 )); then
                (( i++ )) || true
                [[ ${!i:-} =~ ^[0-9]+g$ ]] || { echo "$service needs a MIG profile (1g, 2g)" >&2; usage; }
            fi ;;
        *) echo "unknown service: $service" >&2; usage ;;
    esac
    (( i++ )) || true
done

if (( mig == 1 )); then
    enable_mig
else
    disable_mig
    GPU=$(nvidia-smi -L | grep -oP 'GPU \d+:.*UUID: \KGPU-[0-9a-f-]+' | head -n1)
fi

# Unnamed services get a blank device; they aren't started, this only keeps compose from warning.
ASR_GPU= LLM_GPU= VIDEO_GPU=
services=()
while (( $# > 0 )); do
    service=$1
    shift
    case $service in
        server|sync_agent|dashboard)
            services+=("$service")
            echo "$service"
            continue ;;
        asr_service|llm_extraction_service|video_service) ;;
        *) echo "unknown service: $service" >&2; usage ;;
    esac
    if (( mig == 1 )); then
        [[ ${1:-} =~ ^[0-9]+g$ ]] || { echo "$service needs a MIG profile (1g, 2g)" >&2; usage; }
        device=$(mig_uuid "$1")
        shift
    else
        device=$GPU
    fi
    case $service in
        asr_service)            ASR_GPU=$device ;;
        llm_extraction_service) LLM_GPU=$device ;;
        video_service)          VIDEO_GPU=$device ;;
    esac
    services+=("$service")
    echo "$service: $device"
done

export ASR_GPU LLM_GPU VIDEO_GPU
docker compose up -d "${services[@]}"
hotspot
