# Test Checklist: Intel i5 (8 GB RAM) & Windows 10

Use this checklist when testing `BlinkMe-Windows-Setup-unsigned.exe` on hardware not available during development:

1. **SHA-256 Check:** Verify installer hash matches published checksum.
2. **Per-User Install:** Confirm installation completes without admin rights under `%LOCALAPPDATA%\Programs\BlinkMe`.
3. **First Launch:** Window opens, fits 1366×768 screen, hardware benchmark finishes and writes `%LOCALAPPDATA%\BlinkMe\device_cache.json`.
4. **Offline Mode Test:** After downloading models once in `Settings & Models`, disconnect Wi-Fi/Ethernet and confirm cloaking + scoring + export work with zero network errors.
5. **Process & Verify:**
   - Run **Clean only** on a photo with GPS and an embedded thumbnail; reopen and verify both are gone.
   - Run experimental cloaking on one portrait photo (`Medium`, `Balanced`, `Full`).
   - Record elapsed time (target <= 5 min) and peak RAM in Task Manager (target <= 2 GB, never > 3 GB).
   - Confirm exported PNG has no EXIF/GPS metadata and the original file is byte-identical.
6. **Cancel Responsiveness:** Start processing a photo, click **Cancel** after 5 seconds, wait 15 seconds, confirm 0 `BlinkMe.exe` processes remain.
7. **Uninstall:** Uninstall via Windows Settings → Apps; confirm install folder is removed and user-data deletion prompt works.
