# VoiceClean Alpha 1.0 (pre-release)

by David García (DavertBlaze) · Medellín, Colombia · 2026

Noise reduction (offline and streaming), voice-chain tools (hum, clicks, de-esser, loudness) and voice analysis.
Reads WAV, FLAC, OGG, **M4A/AAC**, MP3, MP4 and more; writes WAV/FLAC.

## Download / Descarga

| Your system / Tu sistema | File / Archivo |
|---|---|
| Windows 10/11 (64-bit) | `VoiceClean-windows-x64.zip` |
| Mac with Apple chip (M1 or later) / Mac con chip Apple | `VoiceClean-macos-arm64.zip` |
| Intel Mac | `VoiceClean-macos-x64.zip` |

Unzip the **whole** file and run `VoiceClean` (`VoiceClean.exe` on Windows). `SHA256SUMS.txt` lets you verify the download.

## First launch: the app is not code-signed / La app no está firmada

- **Windows:** SmartScreen may say "Windows protected your PC". Click **More info → Run anyway**. Some antivirus
  programs flag PyInstaller apps; this is a known false-positive pattern. The source code is in this repository.
- **macOS:** the first time, open **System Settings → Privacy & Security** and click **Open Anyway** for VoiceClean
  (on some macOS versions right-click → Open also works). If it still refuses:
  `xattr -dr com.apple.quarantine /path/to/VoiceClean.app`.

## Please read: this is an alpha

- Tuned and tested on **synthetic** speech and noise only. Not validated on real recordings or by listening tests.
- The classical denoiser does little against babble (other voices). Use `MMSE-LSA` if you hear "musical noise".
- The male/female label in the voice analysis is **experimental and uncalibrated**; the continuous measures (F0,
  formants, vocal-tract length) are the result. It can be switched off.
- These builds were produced automatically and have had little real-world testing. Please report problems in Issues
  with your OS, the file format and the error text.

MIT license. Details, benchmarks and limits: see `README.md`.
