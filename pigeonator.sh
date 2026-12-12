#!/usr/bin/env bash
# Start or stop the pigeon deterrent on the Raspberry Pi.
#
#   ./pigeonator.sh start    run pgn deter in the background
#   ./pigeonator.sh stop     stop it cleanly (the current recording is finished)
#   ./pigeonator.sh status   say whether it is running
#   ./pigeonator.sh auto     start it by day, stop it at night (for cron, see
#                            pigeonator.crontab; needs sunwait and PGN_LATITUDE/
#                            PGN_LONGITUDE)
#
# Server credentials and overrides go in $PGN_DIR/.env (git-ignored), e.g.
#   PGN_BH_SERVER=https://birdhub.vimi.run/api
#   PGN_BH_USER=...
#   PGN_BH_PASSWORD=...
#   PGN_LATITUDE=47.50N     # your location, N or S
#   PGN_LONGITUDE=8.50E     # E or W
set -euo pipefail

# cron runs with a minimal PATH; sunwait is usually installed to ~/.local/bin.
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

PGN_DIR="${PGN_DIR:-$HOME/pigeonator}"
if [ -f "$PGN_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$PGN_DIR/.env"
    set +a
fi

PGN_DEVICE="${PGN_DEVICE:-/dev/video0}"
PGN_OUTPUT_DIR="${PGN_OUTPUT_DIR:-$PGN_DIR/recordings}"
PGN_SOUND="${PGN_SOUND:-sounds/knocking_1.mp3}"
PGN_ALSA_CARD="${PGN_ALSA_CARD:-2}"
PGN_BH_SERVER="${PGN_BH_SERVER:-https://birdhub.vimi.run/api}"
# The camera module's wide-angle lens sees far more than the balcony, and its
# edges are dark and tinted. The camera delivers its whole field binned to
# 1296x972; pgn keeps the window PGN_CROP (x,y,w,h as fractions: here the
# middle 74 % x 56 %, moved right, which is the part of the field the old
# 1920x1080 mode saw, shifted towards the right side of the balcony) and scales
# it to PGN_FRAME_WIDTH x PGN_FRAME_HEIGHT. The detector works on 320x320, so
# more pixels would only cost memory and CPU.
PGN_WIDTH="${PGN_WIDTH:-1296}"
PGN_HEIGHT="${PGN_HEIGHT:-972}"
PGN_CROP="${PGN_CROP:-0.21,0.222,0.741,0.556}"
PGN_FRAME_WIDTH="${PGN_FRAME_WIDTH:-640}"
PGN_FRAME_HEIGHT="${PGN_FRAME_HEIGHT:-360}"
# Smallest moving area (pixels) that counts as motion, and smallest bird box:
# 750 at 640x360 is the share of the picture 3000 was at 1280x720.
PGN_MOTION_AREA="${PGN_MOTION_AREA:-750}"
# Pictures per second for the birdhub server's Live page, sent only while
# someone has it open; 0 turns the live view off.
PGN_LIVE_FPS="${PGN_LIVE_FPS:-2}"
# Review mode (1: on): also upload videos of motion the detector found no bird
# in, each with a summary of the prediction, to label them on the birdhub
# server's Review page and measure the detector on its AI performance page.
PGN_REVIEW="${PGN_REVIEW:-0}"
# Which twilight counts as day for sunwait: daylight (sunrise to sunset),
# civil, nautical or astronomical.
PGN_TWILIGHT="${PGN_TWILIGHT:-civil}"
PID_FILE="$PGN_DIR/logs/pgn.pid"
LOG_FILE="$PGN_DIR/logs/pgn.log"

is_running() {
    [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

start() {
    if is_running; then
        echo "pgn is already running (pid $(cat "$PID_FILE"))"
        return 0
    fi
    mkdir -p "$PGN_DIR/logs" "$PGN_OUTPUT_DIR"
    cd "$PGN_DIR"

    local review_args=()
    if [ "$PGN_REVIEW" = "1" ]; then
        review_args=(--review)
    fi
    local server_args=()
    if [ -n "${PGN_BH_USER:-}" ]; then
        # The password is read by pgn from PGN_BH_PASSWORD, so it does not
        # show up in the process list.
        export PGN_BH_PASSWORD="${PGN_BH_PASSWORD:-}"
        server_args=(--bh_server "$PGN_BH_SERVER" --bh_user "$PGN_BH_USER")
    else
        echo "PGN_BH_USER is not set: running without the birdhub server"
    fi

    # The camera module is driven by libcamera; libcamerify lets pgn use it as
    # a V4L2 device.
    nohup setsid libcamerify ./build/pgn deter \
        --width "$PGN_WIDTH" --height "$PGN_HEIGHT" --crop "$PGN_CROP" \
        --frame_width "$PGN_FRAME_WIDTH" --frame_height "$PGN_FRAME_HEIGHT" \
        --slack 200 \
        --effector sound --sound_path "$PGN_SOUND" --alsa_card "$PGN_ALSA_CARD" \
        --minimum_detections 5 \
        --motion_th_area "$PGN_MOTION_AREA" \
        --live_fps "$PGN_LIVE_FPS" \
        "${review_args[@]}" \
        "${server_args[@]}" \
        "$PGN_DEVICE" "$PGN_OUTPUT_DIR" >>"$LOG_FILE" 2>&1 </dev/null &
    echo $! >"$PID_FILE"
    sleep 2
    if is_running; then
        echo "pgn started (pid $(cat "$PID_FILE")), log: $LOG_FILE"
    else
        echo "pgn exited right away; last lines of $LOG_FILE:"
        tail -n 20 "$LOG_FILE"
        rm -f "$PID_FILE"
        return 1
    fi
}

stop() {
    if ! is_running; then
        echo "pgn is not running"
        rm -f "$PID_FILE"
        return 0
    fi
    local pid
    pid="$(cat "$PID_FILE")"
    # SIGINT lets pgn finish and upload the current recording.
    kill -INT "$pid"
    for _ in $(seq 60); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "pgn did not stop within 60 s; killing it"
        kill -KILL "$pid"
    fi
    rm -f "$PID_FILE"
    echo "pgn stopped"
}

# Start pgn during the day and stop it at night. Run it every few minutes
# from cron: it does nothing when pgn is already in the right state.
auto() {
    if [ -z "${PGN_LATITUDE:-}" ] || [ -z "${PGN_LONGITUDE:-}" ]; then
        echo "set PGN_LATITUDE and PGN_LONGITUDE (e.g. 47.50N and 8.50E) in $PGN_DIR/.env" >&2
        return 1
    fi
    if ! command -v sunwait >/dev/null; then
        echo "sunwait is not installed (see readme)" >&2
        return 1
    fi
    # sunwait poll prints DAY or NIGHT and exits non-zero either way.
    local now
    now="$(sunwait poll "$PGN_TWILIGHT" "$PGN_LATITUDE" "$PGN_LONGITUDE" || true)"
    case "$now" in
        DAY) is_running || start ;;
        NIGHT) if is_running; then stop; fi ;;
        *)
            echo "unexpected answer from sunwait: '$now'" >&2
            return 1 ;;
    esac
}

case "${1:-}" in
    start) start ;;
    stop) stop ;;
    auto) auto ;;
    status)
        if is_running; then echo "pgn is running (pid $(cat "$PID_FILE"))"; else echo "pgn is not running"; fi ;;
    *)
        echo "usage: $0 start|stop|status|auto" >&2
        exit 2 ;;
esac
