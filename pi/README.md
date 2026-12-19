# The camera on another computer

Plug the webcam into a Raspberry Pi and let a Mac elsewhere in the house do the
watching. The Pi shares the picture and sound on your home network and sounds the
siren. The Mac runs yardwatch as before: detection, recording, arming, reports.

```
 webcam + mic ── Raspberry Pi 5 ──── video and sound (RTSP, port 8554) ────► Mac
 speaker ─────── (this folder)  ◄─── siren on / off (MQTT, port 1883) ───── (yardwatch)
```

**This has never run on a real Pi yet.** It was tested in Debian 12 and 13
containers on ARM, with a generated picture and a stand-in for the webcam, the
speaker and systemd. Please do the two tests below before relying on it.

## Set up the Pi

You need a Pi 5 with Raspberry Pi OS (12 "Bookworm" or newer), the **Lite** version
if you can: the desktop has its own sound system, which can hold on to the speaker.
Use a network cable if there is one nearby. Wi-Fi works if the signal is good; the
picture takes about 4 Mbit/s.

**A Pi 5 has no headphone jack.** For the siren, plug in one of:

- a **USB speaker**, or a USB sound card with a speaker. This is the easy way.
- a screen or TV with speakers, over **HDMI**. It has to be switched on.
- **Bluetooth** works on paper, but is the least dependable: the connection can drop,
  and a speaker that sleeps misses the start. Pair and trust it, install
  `bluez-alsa-utils`, and pass `--speaker "bluealsa:DEV=XX:XX:XX:XX:XX:XX,PROFILE=a2dp"`
  to the installer. Not tested.

Then, on the Pi, with the webcam and the speaker plugged in:

```bash
sudo apt update && sudo apt install -y git          # the Lite version comes without it
git clone <this repository's address> yardwatch     # or copy the folder over
cd yardwatch/pi
sudo ./install.sh
sudo ./install.sh test-speaker        # a chirp and 2 s of siren, quietly
sudo ./install.sh test-speaker 1      # at full volume: warn the neighbours
```

yardwatch itself isn't installed there. The installer gets a few Debian packages and
[MediaMTX](https://mediamtx.org) (a fixed version, its checksum verified), finds the
webcam, its microphone and the speaker, makes passwords, starts the services now and
at every boot, and prints the settings for the Mac.

Give the Pi a fixed address: reserve the one it has in your router ("DHCP
reservation" or "static lease"). Otherwise the Mac loses it one day.

## Set up the Mac

1. Copy the printed settings into `config.yaml`. `capture:` and `alarm:` are already in
   there, so change the lines inside them:

   ```yaml
   source: "rtsp://yardwatch:PASSWORD@192.168.1.20:8554/cam"
   capture:
     reconnect_max_backoff_seconds: 5
   alarm:
     play_on: remote        # remote (the Pi) | local (this Mac) | both
     remote:
       host: 192.168.1.20
       port: 1883
       username: yardwatch
       password: "ANOTHER PASSWORD"
       volume: 1.0          # 0 to 1
   ```

   The file now has passwords in it, so keep it to yourself: `chmod 600 config.yaml`.

2. `uv run yardwatch-check`. It tests the connection to the camera and the siren, and
   records a clip with sound. macOS may ask whether your terminal app may use the
   **local network**: allow it (System Settings > Privacy & Security > Local Network).
3. If the webcam has moved, draw the areas again (`uv run yardwatch-zone`). Calibrate
   the floor again in any case (`uv run yardwatch-calibrate`): that belongs to one
   source.
4. `uv run yardwatch --show --walk-test`. The Pi chirps when you enter the area.

### Test that it recovers

While `uv run yardwatch --show` is running, unplug the Pi, wait for **CAMERA LOST** in
the preview, and plug it in again. The picture should be back within about a minute.
Then do the same with only the webcam.

## Looking after it

```bash
sudo ./install.sh show           # print the settings for the Mac again
sudo ./install.sh status         # are the services running?
sudo journalctl -u yardwatch-camera -u yardwatch-siren -n 50
sudo ./install.sh                # after an update, or with another webcam or speaker
sudo ./install.sh uninstall
```

Running it again keeps the passwords and the options. `--new-passwords` makes new ones.
The options are `--size`, `--fps`, `--camera`, `--mic`, `--speaker` (`none`: camera only),
and `--sound`; see `./install.sh --help`.

The Pi 5 can't encode video in hardware, so ffmpeg does it on the processor: 1280x720 at
30 fps. That should take a small part of a Pi 5, but hasn't been measured on one. If
`top` shows it struggling, use `--fps 15`. A webcam that makes H.264 itself is used as it
is, but only if it sends a full picture at least every 2 seconds, because clips can only
start on one.

## How the siren behaves

- **It can't get stuck on.** Each "on" lasts 5 seconds, and the Mac renews it every second.
  If the Mac crashes or the network drops, the Pi goes quiet by itself within 5 seconds.
  The Pi also keeps to `alarm.max_duration_seconds`.
- **It doesn't fail silently.** The Pi confirms that it is really playing. Without an answer
  (about 1.5 s at the start of an alarm, 3 s in the middle of one) the Mac sounds
  instead, and that goes in the log, the events and the report. With `play_on: both` the
  Mac sounds anyway.
- **Stopping:** disarming silences it at once, also while the camera is offline.
- `--mute` silences both.

## Security

- **Passwords:** watching the camera and sounding the siren each need their own, made at
  random by the installer. On the Pi only root and the services can read them. On the Mac
  they are in `config.yaml`, which git ignores.
- **Only what's needed is on:** one RTSP port and one MQTT port. MediaMTX's other protocols
  and its control interface are off. The services run as users without rights, and can't
  write to the system.
- **Not encrypted:** the video, the sound, the siren commands and both passwords travel as
  plain data. Anyone who is on your home network and able to intercept its traffic
  could watch, listen and sound the siren. Protected Wi-Fi or a cable is what keeps
  strangers out, so use WPA2 or WPA3 with a good password, and keep guests and smart
  devices on the guest network.
- **If that isn't enough**, put both computers on a private encrypted network such as
  [WireGuard](https://www.wireguard.com) or [Tailscale](https://tailscale.com), and use the
  Pi's address there in `config.yaml`. This also works from outside the house.
- **Never forward these ports to the internet in your router.** Use one of the two above.

## An old Mac or Windows computer instead

This shares the camera only; the siren stays on the Mac that runs yardwatch
(`play_on: local`). The commands that read the webcam here are from MediaMTX's and
ffmpeg's documentation and haven't been tried with a real one.

1. Install ffmpeg (Mac: `brew install ffmpeg`, Windows: `winget install ffmpeg`).
2. Download MediaMTX **v1.22.1** for your computer from its
   [release page](https://github.com/bluenviron/mediamtx/releases/tag/v1.22.1), and compare
   the checksum with `checksums.sha256` there (Mac: `shasum -a 256 FILE`, Windows:
   `certutil -hashfile FILE SHA256`).
3. Find the names of the webcam and the microphone:

   ```bash
   ffmpeg -f avfoundation -list_devices true -i ""      # Mac
   ffmpeg -f dshow -list_devices true -i dummy          # Windows
   ```

4. Replace the `mediamtx.yml` next to the program with this, with your own long password
   (letters and digits only) and device names:

   ```yaml
   rtsp: true
   rtspTransports: [tcp]
   rtmp: false
   hls: false
   webrtc: false
   srt: false
   moq: false
   authInternalUsers:
     - user: any
       ips: ["127.0.0.1", "::1"]
       permissions: [{action: publish, path: cam}]
     - user: yardwatch
       pass: CHANGE-THIS
       permissions: [{action: read, path: cam}]
   paths:
     cam:
       # Mac:
       runOnInit: >-
         ffmpeg -loglevel warning -f avfoundation -framerate 30 -video_size 1280x720
         -i "HD Pro Webcam C920:HD Pro Webcam C920"
         -c:v libx264 -preset superfast -tune zerolatency -pix_fmt yuv420p -b:v 4M -g 30
         -c:a aac -b:a 128k -ar 48000 -muxdelay 0
         -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/cam
       # Windows: the same, with these instead of the avfoundation lines:
       #   -f dshow -rtbufsize 100M -framerate 30 -video_size 1280x720
       #   -i video="HD Pro Webcam C920":audio="Microphone (HD Pro Webcam C920)"
       runOnInitRestart: true
   ```

5. Start `mediamtx` in a terminal, and allow the camera, the microphone and, on Windows, the
   firewall for **private networks** only. The address for yardwatch is
   `rtsp://yardwatch:PASSWORD@ADDRESS:8554/cam`.
6. Keep the computer from sleeping, and have `mediamtx` start by itself: a login item on
   a Mac, Task Scheduler on Windows. MediaMTX's documentation describes
   [running it as a service](https://mediamtx.org/docs/features/start-on-boot).

## Where this comes from

Put together from what established projects do:

- [MediaMTX](https://github.com/bluenviron/mediamtx): sharing a webcam with `runOnInit`
  and ffmpeg is the recipe in its documentation.
- [Frigate](https://github.com/blakeblackshear/frigate): a central recorder pulls RTSP
  from the cameras, copies it to disk without encoding it again, restarts a stalled
  ffmpeg, and talks to other devices over MQTT.
- [Home Assistant](https://www.home-assistant.io/integrations/siren.mqtt/): the siren's
  messages are those of its MQTT siren, so it could use this siren too.
  [Zigbee2MQTT](https://www.zigbee2mqtt.io) sirens have a longest duration of their own
  as well.
