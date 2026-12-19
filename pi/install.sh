#!/usr/bin/env bash
# Shares a USB webcam (picture and sound) with yardwatch over the home network, and
# sounds yardwatch's siren on this computer's speaker. For Raspberry Pi OS 12 or
# newer, or Debian / Ubuntu. Safe to run again: passwords are kept.
#
#   sudo ./install.sh                 install or update, then print the yardwatch settings
#   sudo ./install.sh show            print the yardwatch settings again
#   sudo ./install.sh test-speaker [VOLUME]   play a chirp and a short siren (0 to 1, default 0.05)
#   sudo ./install.sh status          are the services running?
#   sudo ./install.sh uninstall       remove everything this script installed
#
# Options for installing (kept for the next time):
#   --size 1280x720    picture size              --fps 30         frames per second
#   --camera /dev/v4l/by-id/...  which webcam    --mic NAME       microphone (ALSA name), auto or none
#   --speaker NAME     speaker (ALSA name), auto or none (none = camera only, no siren)
#   --sound FILE.wav   another siren sound (16-bit WAV)
#   --new-passwords    replace the passwords
set -euo pipefail

VERSION=v1.22.1
# From https://github.com/bluenviron/mediamtx/releases/download/v1.22.1/checksums.sha256
declare -A SHA256=(
  [arm64]=8e87db9faa4f875a1edbae708cfc817ded30ea24a0a249a7f30ae46015d53bf7
  [armv7]=59d3229af50547ee05d47f6ed4e5853b033676b820434f8a392f2fcde8ab4a7f
  [amd64]=654fefeaefacec7af6b439ab918cddef24189111a50a6df23ee29aa0c0c31d13
)
PACKAGES=(ca-certificates curl ffmpeg v4l-utils alsa-utils python3)
SIREN_PACKAGES=(mosquitto python3-paho-mqtt)

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The removals further down spell these folders out, so that no mistake in a
# variable can ever make them remove something else.
readonly APP=/opt/yardwatch-camera
readonly ETC=/etc/yardwatch-camera
readonly UNITS=/etc/systemd/system
readonly CAMERA_USER=yardwatch-camera
readonly SIREN_USER=yardwatch-siren
readonly CAMERA_SERVICE=yardwatch-camera.service
readonly SIREN_SERVICES=(yardwatch-siren-broker.service yardwatch-siren.service)
readonly RTSP_PORT=8554

say()  { printf '%s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

need_root() { [[ $EUID -eq 0 ]] || die "run this with sudo: sudo $0 ${*:-}"; }

# KEY=value files. get FILE KEY; put FILE KEY VALUE (keeps the file's owner and mode)
get() { [[ -f $1 ]] && sed -n "s/^$2=//p" "$1" | head -n1 || true; }
put() {
  local rest
  rest=$(grep -v "^$2=" "$1" 2>/dev/null || true)
  { [[ -z $rest ]] || printf '%s\n' "$rest"; printf '%s=%s\n' "$2" "$3"; } > "$1"
}
# Create a file with its final owner and mode before anything is written to it.
private_file() { [[ -e $3 ]] || install -m "$1" -o root -g "$2" /dev/null "$3"; chmod "$1" "$3"; chown "root:$2" "$3"; }

password() { python3 -c 'import secrets; print(secrets.token_hex(16))'; }

architecture() {
  case $(dpkg --print-architecture) in
    arm64) echo arm64 ;;
    armhf) echo armv7 ;;
    amd64) echo amd64 ;;
    *) die "no MediaMTX for $(dpkg --print-architecture); see https://mediamtx.org" ;;
  esac
}

install_packages() {
  local missing=() p
  for p in "$@"; do
    [[ $(dpkg-query -W -f='${Status}' "$p" 2>/dev/null) == "install ok installed" ]] || missing+=("$p")
  done
  ((${#missing[@]})) || return 0
  say "Installing: ${missing[*]}"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${missing[@]}" >/dev/null
  for p in "${missing[@]}"; do
    grep -qx "$p" "$ETC/packages" 2>/dev/null || echo "$p" >> "$ETC/packages"
  done
}

install_mediamtx() (  # in a subshell, so that the trap cleans up whatever happens
  if [[ $(get "$ETC/installed" MEDIAMTX) == "$VERSION" && -x $APP/mediamtx ]]; then
    say "MediaMTX $VERSION is already there."
    return 0
  fi
  arch=$(architecture)
  name=mediamtx_${VERSION}_linux_${arch}.tar.gz
  tmp=$(mktemp -d)
  trap 'rm -rf -- "${tmp:?}"' EXIT
  say "Downloading MediaMTX $VERSION for $arch"
  curl -fsSL --retry 3 -o "$tmp/$name" \
    "https://github.com/bluenviron/mediamtx/releases/download/$VERSION/$name" \
    || die "could not download MediaMTX: check the internet connection"
  echo "${SHA256[$arch]}  $tmp/$name" | sha256sum --check --status \
    || die "the MediaMTX download doesn't have the expected checksum; it was not installed"
  tar -xzf "$tmp/$name" -C "$tmp" --no-same-owner mediamtx LICENSE
  install -m 755 "$tmp/mediamtx" "$APP/mediamtx.new"
  mv "$APP/mediamtx.new" "$APP/mediamtx"
  install -m 644 "$tmp/LICENSE" "$APP/mediamtx.LICENSE"
  put "$ETC/installed" MEDIAMTX "$VERSION"
)

make_user() { # name, groups
  id "$1" >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin "$1"
  usermod -a -G "$2" "$1"
}

hardening() {
  cat <<'EOF'
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ProtectKernelTunables=true
ProtectKernelModules=true
ProtectControlGroups=true
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX AF_NETLINK
RestrictSUIDSGID=true
LockPersonality=true
CapabilityBoundingSet=
DevicePolicy=closed
EOF
}

write_mediamtx_yml() {
  private_file 640 "$CAMERA_USER" "$ETC/mediamtx.yml"
  # Only RTSP over TCP is on. MediaMTX turns the rest on by default.
  cat > "$ETC/mediamtx.yml" <<EOF
# Written by pi/install.sh; changes are lost when it runs again.
logLevel: info
logDestinations: [stdout]

rtsp: true
rtspTransports: [tcp]
rtspAddress: :$RTSP_PORT
rtmp: false
hls: false
webrtc: false
srt: false
moq: false
api: false
metrics: false
pprof: false
playback: false

authMethod: internal
authInternalUsers:
  # The webcam's own ffmpeg, on this computer.
  - user: any
    ips: ["127.0.0.1", "::1"]
    permissions: [{action: publish, path: cam}]
  # Watching always needs the password.
  - user: yardwatch
    pass: $(get "$ETC/passwords" CAMERA)
    permissions: [{action: read, path: cam}]

paths:
  cam:
    runOnInit: /usr/bin/python3 $APP/camera.py publish
    runOnInitRestart: true
EOF
}

write_camera_service() {
  cat > "$UNITS/$CAMERA_SERVICE" <<EOF
[Unit]
Description=yardwatch camera (MediaMTX)
Wants=network-online.target modprobe@videodev.service modprobe@snd.service
After=network-online.target modprobe@videodev.service modprobe@snd.service
StartLimitIntervalSec=0

[Service]
User=$CAMERA_USER
SupplementaryGroups=video audio
WorkingDirectory=$ETC
ExecStart=$APP/mediamtx $ETC/mediamtx.yml
Restart=always
RestartSec=3
$(hardening)
# Only devices whose driver is loaded when this starts count: hence modprobe@ above.
DeviceAllow=char-video4linux rw
DeviceAllow=char-alsa rw

[Install]
WantedBy=multi-user.target
EOF
}

write_siren_services() {
  local port=$1
  cat > "$UNITS/yardwatch-siren-broker.service" <<EOF
[Unit]
Description=yardwatch siren: message broker (Mosquitto)
Wants=network-online.target
After=network-online.target
StartLimitIntervalSec=0

[Service]
User=$SIREN_USER
ExecStart=/usr/sbin/mosquitto -c $ETC/broker/mosquitto.conf
Restart=always
RestartSec=3
$(hardening)

[Install]
WantedBy=multi-user.target
EOF
  cat > "$UNITS/yardwatch-siren.service" <<EOF
[Unit]
Description=yardwatch siren
Wants=yardwatch-siren-broker.service modprobe@snd.service
After=yardwatch-siren-broker.service modprobe@snd.service sound.target
StartLimitIntervalSec=0

[Service]
User=$SIREN_USER
SupplementaryGroups=audio
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/python3 $APP/siren.py serve
Restart=always
RestartSec=3
$(hardening)
DeviceAllow=char-alsa rw

[Install]
WantedBy=multi-user.target
EOF
  install -d -m 750 -o "$SIREN_USER" -g "$SIREN_USER" "$ETC/broker"
  cat > "$ETC/broker/mosquitto.conf" <<EOF
# Written by pi/install.sh; changes are lost when it runs again.
listener $port
allow_anonymous false
password_file $ETC/broker/passwd
acl_file $ETC/broker/acl
persistence false
max_connections 20
max_packet_size 4096
log_dest stdout
log_type error
log_type warning
log_type notice
EOF
  cat > "$ETC/broker/acl" <<EOF
user yardwatch
topic write yardwatch/siren/set
topic read yardwatch/siren/state
topic read yardwatch/siren/availability

user siren
topic read yardwatch/siren/set
topic write yardwatch/siren/state
topic write yardwatch/siren/availability
EOF
  install -m 600 /dev/null "$ETC/broker/passwd"
  # Plain first, then hashed in place, so that no password is ever on a command line.
  printf 'yardwatch:%s\nsiren:%s\n' "$(get "$ETC/passwords" SIREN)" "$(get "$ETC/passwords" SIREN_LOCAL)" \
    > "$ETC/broker/passwd"
  mosquitto_passwd -U "$ETC/broker/passwd"
  chown "$SIREN_USER:$SIREN_USER" "$ETC/broker"/*
  chmod 600 "$ETC/broker"/*
}

port_taken() { ss -Hltn "sport = :$1" 2>/dev/null | grep -q .; }

broker_port() {
  # 1883 is the usual MQTT port. If another broker is using it (Home Assistant's,
  # say), leave that one alone and take the next.
  local port
  port=$(get "$ETC/installed" SIREN_PORT)
  if [[ -z $port ]]; then
    port=1883
    if port_taken 1883; then port=1884; fi
  fi
  echo "$port"
}

address() {
  local ip
  ip=$(ip -4 route get 192.0.2.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n1 || true)
  [[ -n $ip ]] || ip=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
  echo "${ip:-ADDRESS-OF-THIS-COMPUTER}"
}

show() {
  local ip
  [[ -f $ETC/passwords ]] || die "not installed yet: run sudo $0"
  ip=$(address)
  cat <<EOF

== Settings for yardwatch
Put these in config.yaml on the Mac. 'capture:' and 'alarm:' are already in there:
change the lines inside them, don't add a second 'capture:' or 'alarm:'.
They contain passwords, so don't share them.

source: "rtsp://yardwatch:$(get "$ETC/passwords" CAMERA)@$ip:$RTSP_PORT/cam"

capture:
  reconnect_max_backoff_seconds: 5
EOF
  if [[ -n $(get "$ETC/siren.conf" SPEAKER) ]]; then
    cat <<EOF

alarm:
  play_on: remote          # remote (here) | local (the Mac) | both
  remote:
    host: $ip
    port: $(get "$ETC/installed" SIREN_PORT)
    username: yardwatch
    password: "$(get "$ETC/passwords" SIREN)"
    volume: 1.0            # 0 to 1
EOF
  else
    say ""
    say "No siren here (no speaker found), so leave alarm.play_on at local."
  fi
  cat <<EOF

Then run on the Mac:  uv run yardwatch-check

$ip must stay the same: reserve it for this computer in your router (often called
"DHCP reservation" or "static lease").
EOF
  if command -v ufw >/dev/null && ufw status 2>/dev/null | grep -q "Status: active"; then
    say "The firewall (ufw) is on. Allow your home network, e.g.:"
    say "  sudo ufw allow from 192.168.0.0/16 to any port $RTSP_PORT proto tcp"
    say "  sudo ufw allow from 192.168.0.0/16 to any port $(get "$ETC/installed" SIREN_PORT) proto tcp"
  fi
  say "Never forward these ports to the internet in your router."
}

restart() {
  systemctl daemon-reload
  systemctl enable --quiet "$@"
  systemctl restart "$@"
}

remove_siren() {
  systemctl disable --now --quiet "${SIREN_SERVICES[@]}" 2>/dev/null || true
  rm -f /etc/systemd/system/yardwatch-siren-broker.service /etc/systemd/system/yardwatch-siren.service
  rm -f /etc/yardwatch-camera/siren.conf /opt/yardwatch-camera/siren.py /opt/yardwatch-camera/siren.wav
  rm -rf /etc/yardwatch-camera/broker
  systemctl daemon-reload
  if id "$SIREN_USER" >/dev/null 2>&1; then userdel "$SIREN_USER"; fi
}

do_install() {
  local camera='' mic='' speaker='' size='' fps='' sound='' fresh=0 settings key value port since had_broker=1
  local conf=$ETC/camera.conf siren=$ETC/siren.conf opts=$ETC/options
  while (($#)); do
    case $1 in
      --new-passwords) fresh=1; shift; continue ;;
      --size|--fps|--camera|--mic|--speaker|--sound) (($# >= 2)) || die "$1 needs a value" ;;
      *) die "unknown option: $1 (see sudo $0 --help)" ;;
    esac
    value=$2
    [[ $value != *$'\n'* ]] || die "bad value for $1"
    case $1 in
      --size) [[ $value =~ ^[0-9]+x[0-9]+$ ]] || die "--size looks like 1280x720"; size=$value ;;
      --fps) [[ $value =~ ^[1-9][0-9]?$ ]] || die "--fps is a number, like 30"; fps=$value ;;
      --camera) [[ $value == auto || -e $value ]] || die "no such camera: $value"; camera=$value ;;
      --mic) mic=$value ;;
      --speaker) speaker=$value ;;
      --sound) [[ -f $value ]] || die "no such file: $value"; sound=$(realpath "$value") ;;
    esac
    shift 2
  done
  command -v apt-get >/dev/null && command -v systemctl >/dev/null \
    || die "this needs Raspberry Pi OS, Debian or Ubuntu"
  architecture >/dev/null
  [[ -f $HERE/camera.py && -f $HERE/siren.py ]] || die "camera.py and siren.py must be next to this script"
  install -d -m 755 "$APP" "$ETC"
  touch "$opts" "$ETC/installed"
  [[ -z $size ]] || put "$opts" SIZE "$size"
  [[ -z $fps ]] || put "$opts" FPS "$fps"
  [[ -z $camera ]] || put "$opts" CAMERA "${camera#auto}"
  [[ -z $mic ]] || put "$opts" MIC "$mic"
  [[ -z $speaker ]] || put "$opts" SPEAKER "$speaker"

  step "Packages"
  install_packages "${PACKAGES[@]}"
  install_mediamtx

  step "Webcam"
  # Let go of the webcam, so that it can be looked at.
  if systemctl is-active --quiet "$CAMERA_SERVICE"; then
    # Whatever goes wrong from here on, don't leave the camera off.
    trap 'systemctl start "$CAMERA_SERVICE" || true' EXIT
  fi
  systemctl stop --quiet "$CAMERA_SERVICE" 2>/dev/null || true
  camera=$(get "$opts" CAMERA); mic=$(get "$opts" MIC); size=$(get "$opts" SIZE); fps=$(get "$opts" FPS)
  if settings=$(python3 "$HERE/camera.py" detect --camera "$camera" --mic "${mic:-auto}" \
                --size "${size:-1280x720}" --fps "${fps:-30}"); then
    say "$settings" | sed 's/^/  /'
  elif [[ -f $conf ]]; then
    warn "the webcam can't be used right now; keeping the settings from last time"
    settings=$(grep -v -e '^URL=' -e '^#' "$conf")
  else
    die "no usable webcam. Plug it in and run this again"
  fi

  step "Users and passwords"
  make_user "$CAMERA_USER" video,audio
  private_file 600 root "$ETC/passwords"
  for key in CAMERA SIREN SIREN_LOCAL; do
    if ((fresh)) || [[ -z $(get "$ETC/passwords" $key) ]]; then
      put "$ETC/passwords" $key "$(password)"
    fi
  done
  say "Passwords are in $ETC/passwords (only root can read it)."

  private_file 640 "$CAMERA_USER" "$conf"
  { echo "# Written by pi/install.sh; use its options to change this."; echo "$settings"
    echo "URL=rtsp://127.0.0.1:$RTSP_PORT/cam"; } > "$conf"
  install -m 755 "$HERE/camera.py" "$APP/camera.py"
  write_mediamtx_yml
  write_camera_service

  step "Speaker and siren"
  speaker=$(get "$opts" SPEAKER)
  if [[ -z $speaker || $speaker == auto ]]; then
    speaker=$(python3 "$HERE/siren.py" detect) || speaker=''
    if [[ -z $speaker && -f $siren ]]; then
      speaker=$(get "$siren" SPEAKER)
      warn "no speaker found now; keeping the one from last time: $speaker"
    fi
  elif [[ $speaker == none ]]; then
    speaker=''
  fi
  if [[ -z $speaker ]]; then
    warn "no speaker in use, so there will be no siren here. A Raspberry Pi 5 has no headphone
  jack: plug in a USB speaker (or a USB sound card, or an HDMI screen with sound) and run
  this again. Until then the siren sounds on the Mac."
    remove_siren
  else
    if [[ -z $sound ]]; then
      sound=$APP/siren.wav
      [[ -f $sound ]] || sound=$HERE/../sounds/alarm.wav
    fi
    [[ -f $sound ]] || die "siren sound not found: $sound. Copy the whole yardwatch folder here, or use --sound"
    dpkg-query -W -f='${Status}' mosquitto 2>/dev/null | grep -q "ok installed" || had_broker=0
    install_packages "${SIREN_PACKAGES[@]}"
    if ((!had_broker)); then
      # Debian starts a broker of its own. We run ours, with its own settings.
      systemctl disable --now --quiet mosquitto.service 2>/dev/null || true
    fi
    port=$(broker_port)
    put "$ETC/installed" SIREN_PORT "$port"
    make_user "$SIREN_USER" audio
    [[ $sound == "$APP/siren.wav" ]] || install -m 644 "$sound" "$APP/siren.wav"
    install -m 755 "$HERE/siren.py" "$APP/siren.py"
    private_file 640 "$SIREN_USER" "$siren"
    cat > "$siren" <<EOF
# Written by pi/install.sh; use its options to change this.
SPEAKER=$speaker
SOUND=$APP/siren.wav
HOST=127.0.0.1
PORT=$port
USER=siren
PASSWORD=$(get "$ETC/passwords" SIREN_LOCAL)
EOF
    write_siren_services "$port"
    say "The siren will sound on: $speaker"
    say "Try it, quietly:  sudo $0 test-speaker"
  fi

  step "Starting"
  since=$(date '+%F %T')
  restart "$CAMERA_SERVICE"
  trap - EXIT
  if [[ -n $speaker ]]; then restart "${SIREN_SERVICES[@]}"; fi
  check_stream "$since"
  show
}

check_stream() { # since when
  local i
  say "Waiting for the picture..."
  for i in $(seq 1 15); do
    sleep 2
    if systemctl is-active --quiet "$CAMERA_SERVICE" \
        && journalctl -u "$CAMERA_SERVICE" --since "$1" -o cat 2>/dev/null | grep -q "is publishing to path 'cam'"; then
      say "The camera is being shared."
      return 0
    fi
  done
  warn "no picture yet. See why with:  sudo journalctl -u $CAMERA_SERVICE -n 30"
}

do_status() {
  systemctl --no-pager --lines=5 status "$CAMERA_SERVICE" "${SIREN_SERVICES[@]}" || true
}

do_test_speaker() {
  [[ -f $ETC/siren.conf ]] || die "there is no siren here: run sudo $0 with a speaker plugged in"
  [[ ${1:-0.05} =~ ^(0(\.[0-9]+)?|1(\.0+)?|\.[0-9]+)$ ]] || die "the volume is a number from 0 to 1"
  runuser -u "$SIREN_USER" -- python3 "$APP/siren.py" test --volume "${1:-0.05}"
}

do_uninstall() {
  local packages=''
  [[ ! -f $ETC/packages ]] || packages=$(tr '\n' ' ' < "$ETC/packages")
  remove_siren
  systemctl disable --now --quiet "$CAMERA_SERVICE" 2>/dev/null || true
  rm -f /etc/systemd/system/yardwatch-camera.service
  systemctl daemon-reload
  if id "$CAMERA_USER" >/dev/null 2>&1; then userdel "$CAMERA_USER"; fi
  rm -rf /opt/yardwatch-camera /etc/yardwatch-camera
  say "Removed. On the Mac, set source and alarm.play_on in config.yaml back (0 and local)."
  [[ -z $packages ]] || say "These packages were installed for it and are still there: $packages"
}

main() {
  local action=install
  case ${1:-} in
    show|test-speaker|status|uninstall|install) action=$1; shift ;;
    -h|--help|help) sed -n '2,/^set -/p' "$0" | sed '$d; s/^# \{0,1\}//'; return 0 ;;
  esac
  need_root "$action"
  case $action in
    install) do_install "$@" ;;
    show) show ;;
    status) do_status ;;
    test-speaker) do_test_speaker "$@" ;;
    uninstall) do_uninstall ;;
  esac
}

main "$@"
