/// Default address of the Flask server.
/// Run `ipconfig` on the laptop and use its Wi-Fi IPv4 address.
/// The phone and laptop must be on the SAME Wi-Fi (or phone hotspot).
/// You can also change it inside the app: Profile > Server address.
const String kDefaultServerUrl = 'http://192.168.1.10:5000';

/// Length of one recorded sign clip. Most isolated signs take 1.5 - 3 s.
const Duration kClipDuration = Duration(milliseconds: 2500);
